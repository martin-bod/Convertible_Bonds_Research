"""Reproducible convergence and validation report for cbresearch.

Runs every numerical engine of Version 1 at successively doubled resolutions and
writes:

* ``<out>/validation_report.md``: Markdown report (tables, observed orders,
  Richardson extrapolations, AFV comparison, Greeks, Heston against its closed
  form, the library bonds under every model layer), with the software versions;
* ``<out>/data/*.csv``: one CSV per study;
* ``<out>/figures/*.png``: convergence plots (only if matplotlib is installed).

Usage::

    PYTHONPATH=src python scripts/convergence_report.py              # full (~10 min)
    PYTHONPATH=src python scripts/convergence_report.py --quick      # smoke run
    PYTHONPATH=src python scripts/convergence_report.py --no-library # ~1 min

Sections 1-6 take their inputs from :mod:`cbresearch.examples`. Section 7 and 8
read the latest saved snapshot of each bond of ``library/terms`` in
``data/market``. The Monte Carlo has a fixed seed, so two runs on the same
snapshots give identical values (timings excepted).
"""

import argparse
import csv
import datetime as dt
import itertools
import math
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
import scipy

import cbresearch
from cbresearch import examples as ex
from cbresearch.analytics import ConvergenceStudy, run_convergence
from cbresearch.calibration.heston import heston_call_prices
from cbresearch.core.exceptions import ValidationError
from cbresearch.instruments import ConvertibleBond
from cbresearch.market import HestonParameters, MarketData
from cbresearch.pricing.black_scholes import BlackScholesApproximation
from cbresearch.pricing.monte_carlo import MonteCarloPricer
from cbresearch.pricing.trees import CRRPricer, TrinomialPricer
from cbresearch.pricing.tsiveriotis_fernandes import (
    TFBinomialPricer,
    TFEuropeanClosedForm,
    TFPDEPricer,
    TFTrinomialPricer,
)
from cbresearch.risk import (
    BumpSizes,
    Greeks,
    bump_greeks,
    heston_greeks,
    pde_greeks,
    tree_greeks,
)

ROOT = Path(__file__).resolve().parents[1]
#: Categorical slots 1-3 of the reference palette, assigned in fixed order.
COLORS = ("#257de0", "#f47230", "#00b894")
MARKERS = ("o", "s", "^")
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def doubling(start: int, count: int) -> list[int]:
    """``start, 2·start, …`` (``count`` terms)."""
    return [start * 2**k for k in range(count)]


@dataclass(frozen=True)
class Plan:
    """Resolutions of each study (full or quick)."""

    trees: list[int]
    pde: list[int]
    afv: list[int]
    callable_trees: list[int]
    greeks_tree: int
    greeks_pde: tuple[int, int]
    mc_paths: int
    """Monte Carlo paths of sections 6-8."""
    pde_grid: tuple[int, int]
    """Space nodes and time steps of the library PDE prices (section 7)."""


FULL = Plan(
    doubling(100, 7),
    doubling(100, 6),
    doubling(200, 6),
    doubling(200, 7),
    2000,
    (1600, 800),
    20_000,
    (800, 500),
)
QUICK = Plan(
    doubling(100, 3),
    doubling(100, 3),
    doubling(200, 3),
    doubling(200, 3),
    500,
    (400, 200),
    2_000,
    (200, 100),
)


def pricer_fn(
    make: Callable[[int], object], bond: ConvertibleBond, market: MarketData
) -> Callable[[int], float]:
    """``N -> price`` for a pricer factory."""

    def f(n: int) -> float:
        return float(make(n).price(bond, market).price)  # type: ignore[attr-defined]

    return f


# --------------------------------------------------------------------------- studies


def analytic_anchors(plan: Plan) -> tuple[str, list[ConvergenceStudy]]:
    """CRR and trinomial trees against B + κ·Call (no credit, no dividend, no coupon)."""
    b, m = ex.ZERO_COUPON_AMERICAN, ex.MARKET_NO_CREDIT
    ref = BlackScholesApproximation(strict=False).price(b, m).price
    studies = [
        run_convergence(
            pricer_fn(lambda n: CRRPricer(n, smoothing=False), b, m),
            plan.trees,
            reference=ref,
            label="CRR, no smoothing",
        ),
        run_convergence(
            pricer_fn(CRRPricer, b, m),
            plan.trees,
            reference=ref,
            label="CRR, Broadie–Detemple smoothing",
        ),
        run_convergence(
            pricer_fn(TrinomialPricer, b, m),
            plan.trees,
            reference=ref,
            label="Trinomial (λ = √3), smoothing",
        ),
    ]
    intro = (
        "Zero-coupon bond, conversion at any time, r_c = 0, q = 0. Early conversion is never "
        "optimal, so the exact value is the bond floor plus κ Black–Scholes calls: "
        f"**{ref:.8f}**. Risk-free discounting."
    )
    return intro, studies


def tf_european(plan: Plan) -> tuple[str, list[ConvergenceStudy]]:
    """TF trees and PDE against the TF European closed form."""
    b, m = ex.COUPON_EUROPEAN, ex.MARKET
    ref = TFEuropeanClosedForm().price(b, m).price
    studies = [
        run_convergence(
            pricer_fn(TFBinomialPricer, b, m), plan.trees, reference=ref, label="TF binomial"
        ),
        run_convergence(
            pricer_fn(TFTrinomialPricer, b, m), plan.trees, reference=ref, label="TF trinomial"
        ),
        run_convergence(
            pricer_fn(lambda n: TFPDEPricer(n, n), b, m),
            plan.pde,
            reference=ref,
            label="TF PDE, Crank–Nicolson (N = n_space = n_time)",
        ),
    ]
    intro = (
        "4% semi-annual coupons, conversion at maturity only, r = 4%, q = 2%, r_c = 3%, "
        f"σ = 25%. Reference: TF European closed form **{ref:.8f}**."
    )
    return intro, studies


def afv_benchmark(plan: Plan) -> tuple[str, list[ConvergenceStudy], list[dict[int, float]]]:
    """TF PDE on the AFV (2003) callable/putable bond against their Tables 3 and 4."""
    b = ex.AFV_BOND
    studies = [
        run_convergence(
            pricer_fn(lambda n: TFPDEPricer(n, n), b, ex.AFV_MARKET_NO_DEFAULT),
            plan.afv,
            label="No default (Table 3)",
        ),
        run_convergence(
            pricer_fn(lambda n: TFPDEPricer(n, n), b, ex.AFV_MARKET_TF),
            plan.afv,
            label="TF, partially implicit constraints (Table 4)",
        ),
        run_convergence(
            pricer_fn(lambda n: TFPDEPricer(n, n, constraints="projection"), b, ex.AFV_MARKET_TF),
            plan.afv,
            label="TF, explicit constraints (Table 4)",
        ),
    ]
    published = [ex.AFV_NO_DEFAULT, ex.AFV_TF_IMPLICIT, ex.AFV_TF_EXPLICIT]
    intro = (
        "Ayache, Forsyth & Vetzal (2003), Table 1: 8% semi-annual coupons, call 110 (years 2–5), "
        "put 105 at year 3, σ = 20%, r = 5%, r_c = 2%. Our grid is uniform in ln S (theirs is "
        "a finite-volume grid in S), so values agree in the limit, not digit for digit. "
        "N = number of space nodes = number of timesteps."
    )
    return intro, studies, published


def callable_self_convergence(plan: Plan) -> tuple[str, list[ConvergenceStudy]]:
    """Callable bond: no closed form, observed orders from successive differences."""
    b, m = ex.CALLABLE, ex.MARKET
    studies = [
        run_convergence(
            pricer_fn(TFBinomialPricer, b, m), plan.callable_trees, label="TF binomial"
        ),
        run_convergence(
            pricer_fn(TFTrinomialPricer, b, m), plan.callable_trees, label="TF trinomial"
        ),
        run_convergence(
            pricer_fn(lambda n: TFPDEPricer(n, n), b, m),
            plan.afv,
            label="TF PDE, partially implicit",
        ),
    ]
    intro = (
        "Canonical callable bond (call 110 from year 2), same market as section 2. "
        "No reference value: "
        "orders come from successive differences. TF trees converge erratically here "
        "(known limitation, see CHANGELOG); the PDE is the reference engine."
    )
    return intro, studies


def greeks_tables(plan: Plan) -> list[tuple[str, dict[str, Greeks]]]:
    """Greeks of every engine on a European and a callable bond."""
    fine = BumpSizes(spot=1e-3, vol=1e-4, rate=1e-5, credit=1e-5)
    pde = TFPDEPricer(*plan.greeks_pde)
    n = plan.greeks_tree
    out = []
    b, m = ex.COUPON_EUROPEAN, ex.MARKET
    out.append(
        (
            "European coupon bond (reference: TF closed form, fine central bumps)",
            {
                "TF closed form": bump_greeks(TFEuropeanClosedForm(), b, m, fine),
                f"TF binomial (N = {n})": tree_greeks(b, m, kind="binomial", n_steps=n),
                f"TF trinomial (N = {n})": tree_greeks(b, m, kind="trinomial", n_steps=n),
                f"TF PDE {plan.greeks_pde}": pde_greeks(b, m, pde),
            },
        )
    )
    b = ex.CALLABLE
    out.append(
        (
            "Callable bond (no closed form)",
            {
                f"TF trinomial (N = {n})": tree_greeks(b, m, kind="trinomial", n_steps=n),
                f"TF PDE {plan.greeks_pde}": pde_greeks(b, m, pde),
            },
        )
    )
    return out


# ---------------------------------------------------------------- Heston and library

HESTON_TRUTH = HestonParameters(0.09, 2.0, 0.06, 0.8, -0.6)
"""Heston parameters of section 6 (those of ``tests/unit/test_heston.py``)."""


@dataclass(frozen=True)
class _Price:
    price: float


@dataclass(frozen=True)
class HestonClosedForm:
    """Zero-coupon European convertible under Heston: ``F e^{−(r + r_c)T} + κ C_Heston``."""

    def price(self, bond: ConvertibleBond, market: MarketData) -> _Price:
        """Closed-form price (the bond must be a zero-coupon European convertible)."""
        assert market.heston is not None
        k, T = bond.conversion_ratio, bond.maturity
        call = heston_call_prices(
            market.heston, market.spot, [bond.face / k], T, market.rate, market.equity_yield
        )[0]
        risky = market.rate + market.credit_spread
        return _Price(bond.face * math.exp(-risky * T) + k * call)


def heston_against_closed_form(plan: Plan) -> tuple[str, list[tuple[str, float, float, str]]]:
    """Monte Carlo price and Heston Greeks against the closed form (section 6)."""
    b = ex.ZERO_COUPON_EUROPEAN
    m = replace(ex.MARKET_NO_CREDIT, heston=HESTON_TRUTH)
    mc = MonteCarloPricer(n_paths=plan.mc_paths, soft_call_days=None, coco_days=None)
    fine = BumpSizes(spot=1e-3, vol=1e-4, correlation=1e-4, vol_of_vol=1e-4)
    exact = heston_greeks(HestonClosedForm(), b, m, fine)
    res = mc.price(b, m)
    approx = heston_greeks(mc, b, m, BumpSizes(spot=0.02, vol=0.02))
    eh, ah = exact.heston, approx.heston
    assert eh is not None
    assert ah is not None
    h = HESTON_TRUTH
    intro = (
        f"Zero-coupon bond, conversion at maturity only, T = {b.maturity:g}, r = "
        f"{m.rate:.0%}, q = {m.dividend_yield:.0%}, no credit. Heston (v0, κ, θ, ξ, ρ) = "
        f"({h.v0:g}, {h.kappa:g}, {h.theta:g}, {h.xi:g}, {h.rho:g}): the Feller condition "
        "fails, as for the calibrated equities. The bond is a bond plus κ Heston calls, "
        "so the price and every sensitivity are known in closed form (characteristic "
        "function, fine central differences). Monte Carlo: "
        f"{plan.mc_paths:,} paths, daily full truncation Euler, central bumps with common "
        "random numbers (`heston_greeks`). Vegas, ρ and ξ are per 0.01 of the parameter."
    )
    stderr = float(res.diagnostics["stderr"])
    rows = [
        ("Price", HestonClosedForm().price(b, m).price, res.price, f"± {stderr:.3f}"),
        ("Delta", exact.delta, approx.delta, ""),
        ("Delta min. variance", eh.delta_mv, ah.delta_mv, ""),
        ("Vega √v0", eh.vega_v0, ah.vega_v0, ""),
        ("Vega √θ", eh.vega_theta, ah.vega_theta, ""),
        ("Correlation ρ", eh.correlation, ah.correlation, ""),
        ("Vol of vol ξ", eh.vol_of_vol, ah.vol_of_vol, ""),
    ]
    return intro, rows


LIBRARY_CONVERSION = "Contingent (stock price trigger until the free period)"
LIBRARY_RECOVERY = 0.4
"""Recovery of the Heston + default fit (the GUI's value when the form's R is 0)."""


@dataclass(frozen=True)
class LibraryBond:
    """Prices of one library bond under every model layer (section 7)."""

    bond_id: str
    snapshot: str
    inputs: dict[str, str]
    prices: dict[str, tuple[float, float | None] | None]
    """Clean price and Monte Carlo standard error per layer (``None``: not available)."""
    heston: Greeks | None
    seconds: float


def library_layers(plan: Plan) -> list[LibraryBond]:
    """Every library bond, latest snapshot, under the model layers of section 7."""
    from cbresearch.gui import library_service as ls
    from cbresearch.gui.service import Model, ModelSpec, price
    from cbresearch.gui.service import greeks as gui_greeks
    from cbresearch.instruments.library import load_terms
    from cbresearch.market.yahoo import MarketSnapshot

    n_space, n_time = plan.pde_grid
    tf = ModelSpec(n_space=n_space, n_time=n_time)
    hazard = replace(tf, model=Model.HAZARD_PDE)
    mc = ModelSpec(model=Model.MONTE_CARLO, n_paths=plan.mc_paths)
    out = []
    for bond_id in sorted(ls.bond_choices().values()):
        files = sorted(ls.saved_snapshots(bond_id))
        if not files:
            continue
        start = time.perf_counter()
        terms = load_terms(bond_id)
        snap = MarketSnapshot.load(files[-1])
        day = snap.valuation_date
        bond = ls.bond_at(terms, day, LIBRARY_CONVERSION)
        flat = ls.market_inputs(snap, terms, "surface").to_market()
        curves = ls.curve_market(flat, snap, bond.maturity, day)
        has_surface = ls.calibrate(snap).surface is not None

        def clean(m: MarketData, spec: ModelSpec) -> tuple[float, float | None]:
            r = price(bond, m, spec)  # noqa: B023
            se = r.diagnostics.get("stderr")
            return r.price - r.accrued_interest, None if se is None else float(se)

        prices: dict[str, tuple[float, float | None] | None] = {
            "TF PDE, flat rate and spread": clean(flat, tf),
            "TF PDE, curves": clean(curves, tf),
            "Hedge-model PDE, curves": clean(curves, hazard),
        }
        inputs = {
            "snapshot": snap.as_of,
            "maturity (years)": f"{bond.maturity:.2f}",
            "spot / conversion price": f"{snap.spot:.2f} / {terms.conversion_price:.2f}",
            "σ (surface at conversion price, horizon)": f"{flat.volatility:.1%}",
            "r / r_c at maturity": f"{flat.rate:.2%} / {flat.credit_spread:.2%}",
        }
        heston_g: Greeks | None = None
        if has_surface:
            prices["Hedge-model PDE, curves, local vol"] = clean(
                ls.local_vol_market(curves, snap, terms, bond), hazard
            )
        else:
            prices["Hedge-model PDE, curves, local vol"] = None
        prices["Monte Carlo, curves, instantaneous triggers"] = clean(
            curves, replace(mc, trading_days=False)
        )
        prices["Monte Carlo, curves"] = clean(curves, mc)
        if has_surface:
            hes = ls.heston_market(curves, snap, terms)
            prices["Monte Carlo, curves, Heston"] = clean(hes, mc)
            fit = ls.heston_calibration(snap)
            p = fit.params
            inputs["Heston √v0 / √θ / κ / ξ / ρ"] = (
                f"{p.v0**0.5:.0%} / {p.theta**0.5:.0%} / {p.kappa:.2f} / {p.xi:.2f} / {p.rho:+.2f}"
            )
            inputs["Heston fit (RMS)"] = f"{fit.rmse * 100:.2f} vol pts"
            try:
                joint = ls.heston_default_calibration(snap, LIBRARY_RECOVERY, flat.credit_spread)
                jm = ls.heston_market(
                    curves.bumped(credit_spread=joint.implied_spread - flat.credit_spread),
                    snap,
                    terms,
                    joint.params,
                )
                js = replace(mc, eta=1.0, recovery=joint.recovery, alpha=0.0)
                prices["Monte Carlo, curves, Heston + default fit"] = clean(jm, js)
                inputs["Heston + default: p / ρ"] = f"{joint.hazard:.2%} / {joint.params.rho:+.2f}"
            except ValidationError:
                prices["Monte Carlo, curves, Heston + default fit"] = None
            heston_g = gui_greeks(bond, hes, mc)
        else:
            prices["Monte Carlo, curves, Heston"] = None
            prices["Monte Carlo, curves, Heston + default fit"] = None
        out.append(
            LibraryBond(bond_id, snap.as_of, inputs, prices, heston_g, time.perf_counter() - start)
        )
        print(f"    {bond_id}: {out[-1].seconds:.0f} s", file=sys.stderr)
    return out


# --------------------------------------------------------------------------- output


def slug(text: str) -> str:
    """File-name-safe identifier."""
    keep = "".join(c.lower() if c.isascii() and c.isalnum() else "_" for c in text)
    return "_".join(p for p in keep.split("_") if p)


def write_csv(
    path: Path, study: ConvergenceStudy, published: dict[int, float] | None = None
) -> None:
    """One row per resolution."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["N", "value", "difference", "error", "order", "seconds"]
            + (["published"] if published else [])
        )
        for r in study.rows:
            row = [r.resolution, r.value, r.difference, r.error, r.order, round(r.seconds, 4)]
            if published:
                row.append(published.get(r.resolution))
            w.writerow(["" if x is None else x for x in row])


def plot_errors(path: Path, title: str, studies: list[ConvergenceStudy]) -> bool:
    """Log-log |error| (or |difference|) against N; one series per study."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(7.0, 4.2), dpi=150)
    for k, s in enumerate(studies):
        use_err = s.reference is not None
        pts = [
            (r.resolution, abs(r.error if use_err else r.difference))  # type: ignore[arg-type]
            for r in s.rows
            if (r.error if use_err else r.difference) not in (None, 0.0)
        ]
        if not pts:
            continue
        x, y = zip(*pts, strict=True)
        ax.loglog(
            x,
            y,
            color=COLORS[k],
            marker=MARKERS[k],
            markersize=6,
            linewidth=2,
            label=s.label,
            markeredgecolor="white",
            markeredgewidth=1,
        )
    ylabel = "|error|" if studies[0].reference is not None else "|V(N) − V(N/2)|"
    ticks = sorted({r.resolution for s in studies for r in s.rows})
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("N (steps or nodes)", color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.set_title(title, color=INK, loc="left", fontsize=11)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return True


def git_commit() -> str:
    """Short commit hash, with ``+dirty`` if the tree has changes."""
    try:
        h = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return h + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def study_section(intro: str, studies: list[ConvergenceStudy], figure: str | None) -> list[str]:
    """Markdown for one group of studies."""
    lines = [intro, ""]
    if figure:
        lines += [f"![convergence](figures/{figure})", ""]
    for s in studies:
        lines += [f"**{s.label}**", "", s.to_markdown(), ""]
        orders = [r.order for r in s.rows[-2:]]
        p = orders[-1]
        if p is None:
            continue
        if s.reference is not None:
            lines += [f"Observed order on the finest pair: {p:.2f}.", ""]
        elif orders[0] is not None and p > 0 and abs(p - orders[0]) < 0.3:
            lines += [
                f"Observed orders {orders[0]:.2f}, {p:.2f}: Richardson extrapolation "
                f"{s.extrapolated():.6f}.",
                "",
            ]
        else:
            lines += [
                "Observed orders are not stable: no Richardson extrapolation "
                "(the sequence is not in its asymptotic regime).",
                "",
            ]
    return lines


def afv_table(studies: list[ConvergenceStudy], published: list[dict[int, float]]) -> list[str]:
    """Side-by-side comparison with the published values."""
    head = "| N |" + "".join(f" {s.label.split(' (')[0]} | AFV |" for s in studies)
    lines = [head, "|---:|" + "---:|---:|" * len(studies)]
    for i, r in enumerate(studies[0].rows):
        cells = [str(r.resolution)]
        for s, pub in zip(studies, published, strict=True):
            v = s.rows[i].value
            ref = pub.get(r.resolution)
            cells += [f"{v:.5f}", "" if ref is None else f"{ref:.5f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def greeks_markdown(title: str, table: dict[str, Greeks]) -> list[str]:
    """One row per engine."""
    names = [f.name for f in fields(Greeks) if f.name != "heston"]
    lines = [
        f"**{title}**",
        "",
        "| engine | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
    ]
    for engine, g in table.items():
        lines.append(f"| {engine} | " + " | ".join(f"{getattr(g, k):.6f}" for k in names) + " |")
    return [*lines, ""]


def heston_markdown(rows: list[tuple[str, float, float, str]]) -> list[str]:
    """Closed form against Monte Carlo (section 6)."""
    lines = [
        "| quantity | closed form | Monte Carlo | difference | |",
        "|---|---:|---:|---:|---|",
    ]
    for name, exact, mc, note in rows:
        lines.append(f"| {name} | {exact:.6f} | {mc:.6f} | {mc - exact:+.6f} | {note} |")
    return [*lines, ""]


def library_markdown(bonds: list[LibraryBond], out: Path) -> list[str]:
    """Inputs, prices by layer and Heston Greeks of the library bonds (sections 7-8)."""
    ids = [b.bond_id for b in bonds]
    head = "| | " + " | ".join(ids) + " |"
    rule = "|---|" + "---:|" * len(ids)
    keys = list(dict.fromkeys(k for b in bonds for k in b.inputs))
    lines = ["**Inputs**", "", head, rule]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(b.inputs.get(k, "n/a") for b in bonds) + " |")
    layers = list(dict.fromkeys(k for b in bonds for k in b.prices))

    def cell(v: tuple[float, float | None] | None) -> str:
        if v is None:
            return "n/a"
        return f"{v[0]:.2f}" + ("" if v[1] is None else f" ± {v[1]:.2f}")

    lines += ["", "**Clean prices per 100**", "", head, rule]
    for k in layers:
        lines.append(f"| {k} | " + " | ".join(cell(b.prices.get(k)) for b in bonds) + " |")
    lines += ["", "**Change from the layer above**", "", head, rule]
    for prev, k in itertools.pairwise(layers):
        cells = []
        for b in bonds:
            a, c = b.prices.get(prev), b.prices.get(k)
            if k == "Monte Carlo, curves, instantaneous triggers":
                a = b.prices.get("Hedge-model PDE, curves")
            cells.append("n/a" if a is None or c is None else f"{c[0] - a[0]:+.2f}")
        ref = " (from the hedge-model PDE, curves)" if k == "Monte Carlo, curves" else ""
        lines.append(f"| {k}{ref} | " + " | ".join(cells) + " |")
    lines += ["", f"Computation time: {' / '.join(f'{b.seconds:.0f} s' for b in bonds)}.", ""]

    data = out / "data" / "library_model_layers.csv"
    data.parent.mkdir(parents=True, exist_ok=True)
    with data.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond", "snapshot", "layer", "clean_price", "stderr"])
        for b in bonds:
            for k, v in b.prices.items():
                w.writerow(
                    [
                        b.bond_id,
                        b.snapshot,
                        k,
                        "" if v is None else v[0],
                        "" if v is None or v[1] is None else v[1],
                    ]
                )
    return lines


def library_greeks_markdown(bonds: list[LibraryBond]) -> list[str]:
    """Heston Greeks of the library bonds (section 8)."""
    from cbresearch.instruments.library import load_terms

    lines = [
        "| bond | Δ / κ | Δ_MV / κ | Vega | Vega √v0 | Vega √θ | ρ | ξ | Gamma | Theta |",
        "|---|" + "---:|" * 9,
    ]
    for b in bonds:
        g = b.heston
        if g is None or g.heston is None:
            lines.append(f"| {b.bond_id} |" + " n/a |" * 9)
            continue
        h = g.heston
        kappa = load_terms(b.bond_id).to_bond(dt.date.fromisoformat(b.snapshot)).conversion_ratio
        lines.append(
            f"| {b.bond_id} | {g.delta / kappa:.1%} | {h.delta_mv / kappa:.1%} | "
            f"{g.vega:.3f} | {h.vega_v0:.3f} | {h.vega_theta:.3f} | {h.correlation:+.4f} | "
            f"{h.vol_of_vol:+.4f} | {g.gamma:.5f} | {g.theta:+.4f} |"
        )
    return [*lines, ""]


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quick", action="store_true", help="coarse resolutions (smoke run)")
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "docs" / "research",
        help="output directory (default: docs/research)",
    )
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-library", action="store_true", help="skip sections 7-8 (library bonds)")
    args = ap.parse_args(argv)
    plan = QUICK if args.quick else FULL
    out: Path = args.output
    figs = not args.no_figures

    md = [
        "# Validation and convergence report",
        "",
        "Generated by `scripts/convergence_report.py`"
        + (" with `--quick`" if args.quick else "")
        + ". Do not edit by hand.",
        "",
        "| item | value |",
        "|---|---|",
        f"| date (UTC) | {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M} |",
        f"| cbresearch | {cbresearch.__version__} (commit {git_commit()}) |",
        f"| Python | {platform.python_version()} |",
        f"| NumPy / SciPy | {np.__version__} / {scipy.__version__} |",
        f"| platform | {platform.platform()} |",
        "",
        "Conventions: dirty prices per 100 nominal at t = 0, S = 100. *difference* is "
        "V(N) − V(N/2); *error* is V(N) − reference; *order* is the observed order "
        "log₂ of successive error (or difference) ratios. Timings are wall-clock, one run.",
        "",
    ]

    def section(
        n: int,
        title: str,
        intro: str,
        studies: list[ConvergenceStudy],
        published: list[dict[int, float]] | None = None,
    ) -> None:
        name = slug(title)
        pubs = published or [None] * len(studies)  # type: ignore[list-item]
        for s, pub in zip(studies, pubs, strict=True):
            write_csv(out / "data" / f"{name}__{slug(s.label)}.csv", s, pub)
        fig = (
            f"{name}.png"
            if figs and plot_errors(out / "figures" / f"{name}.png", title, studies)
            else None
        )
        md.extend([f"## {n}. {title}", ""])
        md.extend(study_section(intro, studies, fig))
        print(f"  done: {title}", file=sys.stderr)

    print("Running studies...", file=sys.stderr)
    section(1, "Trees against Black–Scholes", *analytic_anchors(plan))
    section(2, "TF engines against the TF European closed form", *tf_european(plan))
    intro, studies, published = afv_benchmark(plan)
    section(3, "AFV (2003) benchmark", intro, studies, published)
    md.extend(["**Comparison with the published values**", "", *afv_table(studies, published), ""])
    section(4, "Callable bond self-convergence", *callable_self_convergence(plan))

    md.extend(
        [
            "## 5. Greeks",
            "",
            "Units: delta per unit of spot, gamma per unit² of spot, vega per vol point, "
            "theta per calendar day, rho and credit rho per basis point.",
            "",
        ]
    )
    for title, table in greeks_tables(plan):
        md.extend(greeks_markdown(title, table))
    print("  done: Greeks", file=sys.stderr)

    intro, rows = heston_against_closed_form(plan)
    md.extend(["## 6. Heston: Monte Carlo against the closed form", "", intro, ""])
    md.extend(heston_markdown(rows))
    print("  done: Heston", file=sys.stderr)

    if not args.no_library:
        bonds = library_layers(plan)
        md.extend(
            [
                "## 7. Library bonds under every model layer",
                "",
                "Latest saved snapshot of each bond of `library/terms`, as the CB Pricer "
                "Arb window prices it: contingent conversion, dividend yield, σ read on "
                "the calibrated surface at the conversion price and the bond's horizon. "
                "Each row adds one layer: the snapshot's risk-free and credit curves "
                "(shifted to the flat values at maturity), the hedge model's Poisson "
                "default (η = 0, R = 0), the Dupire local volatility, the Monte Carlo "
                "(first with the PDE's instantaneous triggers, compared with the "
                "hedge-model PDE, then with the soft call and contingent conversion "
                "counted on 20 of 30 trading days), "
                "Heston calibrated to every expiry (level shifted to σ), and Heston "
                f"fitted together with a constant default intensity (η = 1, R = "
                f"{LIBRARY_RECOVERY:.0%}, spread p (1 − R)). PDE grid {plan.pde_grid}, "
                f"Monte Carlo {plan.mc_paths:,} paths (± one standard error). *n/a*: "
                "the snapshot has no calibrated surface.",
                "",
            ]
        )
        md.extend(library_markdown(bonds, out))
        md.extend(
            [
                "## 8. Greeks under Heston, library bonds",
                "",
                "Monte Carlo under Heston (row *Monte Carlo, curves, Heston* of section 7), "
                "`heston_greeks`. Δ / κ and Δ_MV / κ: model and minimum-variance Delta as "
                "a fraction of the conversion shares. Vegas per vol point, ρ and ξ per "
                "+0.01, Gamma per unit² of share price, Theta per calendar day. ρ and ξ "
                "are noisy at this number of paths: read their sign and order of "
                "magnitude only.",
                "",
            ]
        )
        md.extend(library_greeks_markdown(bonds))
        print("  done: library", file=sys.stderr)

    out.mkdir(parents=True, exist_ok=True)
    report = out / "validation_report.md"
    report.write_text("\n".join(md).rstrip() + "\n")
    print(f"Report written to {report}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
