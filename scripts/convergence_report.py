"""Reproducible convergence and validation report for cbresearch.

Runs every numerical engine of Version 1 at successively doubled resolutions and
writes:

* ``<out>/validation_report.md``: Markdown report (tables, observed orders,
  Richardson extrapolations, AFV comparison, Greeks), with the software versions;
* ``<out>/data/*.csv``: one CSV per study;
* ``<out>/figures/*.png``: convergence plots (only if matplotlib is installed).

Usage::

    PYTHONPATH=src python scripts/convergence_report.py            # full (~1 min)
    PYTHONPATH=src python scripts/convergence_report.py --quick    # smoke run (~5 s)

All inputs come from :mod:`cbresearch.examples`; nothing is random, so two runs
give identical values (timings excepted).
"""

import argparse
import csv
import datetime as dt
import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import scipy

import cbresearch
from cbresearch import examples as ex
from cbresearch.analytics import ConvergenceStudy, run_convergence
from cbresearch.instruments import ConvertibleBond
from cbresearch.market import MarketData
from cbresearch.pricing.black_scholes import BlackScholesApproximation
from cbresearch.pricing.trees import CRRPricer, TrinomialPricer
from cbresearch.pricing.tsiveriotis_fernandes import (
    TFBinomialPricer,
    TFEuropeanClosedForm,
    TFPDEPricer,
    TFTrinomialPricer,
)
from cbresearch.risk import BumpSizes, Greeks, bump_greeks, pde_greeks, tree_greeks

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


FULL = Plan(
    doubling(100, 7), doubling(100, 6), doubling(200, 6), doubling(200, 7), 2000, (1600, 800)
)
QUICK = Plan(
    doubling(100, 3), doubling(100, 3), doubling(200, 3), doubling(200, 3), 500, (400, 200)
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
    names = [f.name for f in fields(Greeks)]
    lines = [
        f"**{title}**",
        "",
        "| engine | " + " | ".join(names) + " |",
        "|---|" + "---:|" * len(names),
    ]
    for engine, g in table.items():
        lines.append(f"| {engine} | " + " | ".join(f"{getattr(g, k):.6f}" for k in names) + " |")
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

    out.mkdir(parents=True, exist_ok=True)
    report = out / "validation_report.md"
    report.write_text("\n".join(md).rstrip() + "\n")
    print(f"Report written to {report}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
