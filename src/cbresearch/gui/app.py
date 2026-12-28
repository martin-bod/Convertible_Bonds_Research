"""Desktop pricer for convertible bonds (Tkinter).

Layout
------
* Top: contract, clauses, market and model inputs, with the *Price* and
  *Greeks* buttons, at their natural height.
* Bottom left: pricing result with every useful quantity and the inputs used.
* Bottom right: Greeks, one tab per Greek with its profile against the spot, and
  the *Hedging* tab: delta-hedge simulation of the priced bond (P&L distribution,
  attribution, break-even volatility).

Run with ``cbresearch-gui`` or ``python -m cbresearch.gui``. Computations run in
a worker thread so the window stays responsive; widgets are only touched from
the Tk main loop.
"""

import queue
import threading
import tkinter as tk
from collections.abc import Callable
from dataclasses import dataclass
from tkinter import messagebox, ttk
from typing import Any, Literal

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from cbresearch.gui.hedging_service import REBALANCING, HedgeInputs, HedgeReport, simulate_hedge
from cbresearch.gui.service import (
    GREEKS_INFO,
    HAZARD_MODELS,
    PDE_MODELS,
    PRESETS,
    SINGLE_FACTOR_DISCOUNTING,
    TF_MODELS,
    TREE_MODELS,
    ContractInputs,
    GreekInfo,
    MarketInputs,
    Model,
    ModelSpec,
    Valuation,
    delta_percent,
    greek_profile,
    greek_rows,
    greeks,
    profile_spots,
    value,
)
from cbresearch.instruments import ConvertibleBond
from cbresearch.market import MarketData
from cbresearch.pricing.credit import RecoveryBasis
from cbresearch.pricing.policy import CallTreatment
from cbresearch.pricing.trees import Discounting
from cbresearch.pricing.tsiveriotis_fernandes import ConstraintMethod
from cbresearch.risk import Greeks

BLUE, INK_2, GRID = "#257de0", "#666666", "#e6e6e6"
ENGINE = {
    Model.BLACK_SCHOLES: "analytic formulas",
    Model.TF_CLOSED_FORM: "central bumps of the closed form",
    Model.CRR: "Pelsser–Vorst tree (Δ, Γ, Θ) and central bumps",
    Model.TRINOMIAL: "Pelsser–Vorst tree (Δ, Γ, Θ) and central bumps",
    Model.TF_BINOMIAL: "Pelsser–Vorst tree (Δ, Γ, Θ) and central bumps",
    Model.TF_TRINOMIAL: "Pelsser–Vorst tree (Δ, Γ, Θ) and central bumps",
    Model.TF_PDE: "PDE grid (Δ, Γ, Θ) and frozen-grid bumps",
    Model.HAZARD_PDE: "PDE grid (Δ, Γ, Θ) and frozen-grid bumps",
    Model.MONTE_CARLO: "central bumps with common random numbers (slow: no profiles; "
    "under Heston also the Vega split, ρ, ξ and the minimum-variance Delta)",
}


class InputError(ValueError):
    """A form field could not be read."""


@dataclass(frozen=True, slots=True)
class Field:
    """One form entry: key, label, unit and whether it is entered in percent."""

    key: str
    label: str
    unit: str = ""
    percent: bool = False


CONTRACT_FIELDS = (
    Field("face", "Face value"),
    Field("maturity", "Maturity", "years"),
    Field("conversion_ratio", "Conversion ratio κ", "shares"),
    Field("coupon_rate", "Coupon rate", "%", percent=True),
)
CALL_FIELDS = (
    Field("call_start", "Call from", "years"),
    Field("call_end", "Call until", "years"),
    Field("call_price", "Call price (clean)"),
    Field("call_trigger", "Soft-call trigger", "% conv. price", percent=True),
)
PUT_FIELDS = (Field("put_date", "Put date", "years"), Field("put_price", "Put price (clean)"))
HEDGE_FIELDS_LEFT = (
    Field("hedge_vol", "Realised vol", "%", percent=True),
    Field("hedge_horizon", "Horizon", "years"),
    Field("hedge_paths", "Paths"),
    Field("hedge_seed", "Seed"),
)
HEDGE_FIELDS_RIGHT = (
    Field("hedge_cost", "Share cost", "bps"),
    Field("hedge_ratio", "Hedge ratio", "% of Δ", percent=True),
    Field("hedge_funding", "Funding spread", "%", percent=True),
    Field("hedge_price", "Purchase price", "dirty, blank: auto"),
)
HEDGE_FIELDS_SCENARIO = (
    Field("hedge_drift", "Share drift", "%/y, blank: risk-neutral", percent=True),
    Field("hedge_shock", "Implied vol shock", "vol pts", percent=True),
    Field("hedge_shock_t", "Shock date", "years, blank: mid"),
    Field("hedge_vol_after", "Realised vol after", "%, blank: same", percent=True),
)
HAZARD_FIELDS = (
    Field("eta", "Share jump on default η", "0–1"),
    Field("recovery", "Recovery R", "%", percent=True),
    Field("alpha", "Hazard exponent α", "p ∝ S^α"),
)
MARKET_FIELDS = (
    Field("spot", "Spot S"),
    Field("volatility", "Volatility σ", "%", percent=True),
    Field("rate", "Risk-free rate r", "%", percent=True),
    Field("dividend_yield", "Dividend yield q", "%", percent=True),
    Field("credit_spread", "Credit spread r_c", "%", percent=True),
    Field("borrow_cost", "Borrow cost b", "%", percent=True),
)


class PricerApp:
    """Main window."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.vars: dict[str, tk.StringVar] = {}
        self.flags: dict[str, tk.BooleanVar] = {}
        self.entries: dict[str, ttk.Entry | tk.Entry] = {}
        self.labels: dict[str, ttk.Label] = {}
        self.valuation: Valuation | None = None
        self.events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.busy = False
        self._hedge_auto_vol = ""

        root.title("cbresearch — convertible bond pricer")
        # fit the screen (e.g. a 13" laptop): the inputs keep their natural height
        width = min(1440, root.winfo_screenwidth() - 40)
        height = min(940, root.winfo_screenheight() - 80)
        root.geometry(f"{width}x{height}+20+20")
        root.minsize(min(1150, width), min(700, height))
        style = ttk.Style(root)
        style.configure("Big.TLabel", font=("TkDefaultFont", 22, "bold"))
        style.configure("Title.TLabel", font=("TkDefaultFont", 12, "bold"))
        style.configure("Treeview", rowheight=22)

        outer = ttk.Frame(root, padding=8)
        outer.pack(fill="both", expand=True)
        outer.rowconfigure(0, weight=0)  # inputs: natural height, buttons never cut
        outer.rowconfigure(1, weight=1)  # results and Greeks take the rest
        outer.columnconfigure(0, weight=1)

        self._build_inputs(outer)
        bottom = ttk.Frame(outer)
        bottom.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        bottom.rowconfigure(0, weight=1)
        bottom.columnconfigure(0, weight=1, uniform="quarter")
        bottom.columnconfigure(1, weight=1, uniform="quarter")
        self._build_results(bottom)
        self._build_greeks(bottom)

        self.status = tk.StringVar(value="Enter the parameters and press Price.")
        ttk.Label(root, textvariable=self.status, anchor="w", padding=(10, 2)).pack(fill="x")

        self._load_preset(next(iter(PRESETS)))
        self._on_model_change()
        self.root.after(100, self._poll)

    # ------------------------------------------------------------------ building

    def _entry(self, parent: tk.Misc, row: int, f: Field) -> None:
        label = ttk.Label(parent, text=f.label)
        label.grid(row=row, column=0, sticky="w", pady=2)
        self.labels[f.key] = label
        var = self.vars.setdefault(f.key, tk.StringVar())
        entry = ttk.Entry(parent, textvariable=var, width=11, justify="right")
        entry.grid(row=row, column=1, sticky="ew", padx=4, pady=2)
        ttk.Label(parent, text=f.unit, foreground=INK_2).grid(row=row, column=2, sticky="w")
        self.entries[f.key] = entry

    def _check(
        self, parent: tk.Misc, row: int, key: str, text: str, command: Callable[[], None] | None
    ) -> None:
        var = self.flags.setdefault(key, tk.BooleanVar())
        cb = ttk.Checkbutton(parent, text=text, variable=var)
        if command is not None:
            cb.configure(command=command)
        cb.grid(row=row, column=0, columnspan=3, sticky="w", pady=(6, 2))

    def _combo(
        self, parent: tk.Misc, row: int, key: str, label: str, values: list[str]
    ) -> ttk.Combobox:
        name = ttk.Label(parent, text=label)
        name.grid(row=row, column=0, sticky="w", pady=2)
        self.labels[key] = name
        var = self.vars.setdefault(key, tk.StringVar(value=values[0]))
        box = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=24)
        box.grid(row=row, column=1, columnspan=2, sticky="ew", padx=4, pady=2)
        return box

    def _build_inputs(self, outer: ttk.Frame) -> None:
        top = ttk.Frame(outer)
        top.grid(row=0, column=0, sticky="nsew")
        for c in range(4):
            top.columnconfigure(c, weight=1, uniform="inputs")
        top.rowconfigure(0, weight=1)

        contract = ttk.LabelFrame(top, text="Contract", padding=8)
        contract.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        for i, f in enumerate(CONTRACT_FIELDS):
            self._entry(contract, i, f)
        n = len(CONTRACT_FIELDS)
        self._combo(contract, n, "coupon_frequency", "Coupons per year", ["1", "2", "4", "12"])
        self._check(contract, n + 1, "european", "Conversion at maturity only (European)", None)
        self._check(
            contract, n + 2, "accrued_on_conversion", "Accrued interest paid on conversion", None
        )

        clauses = ttk.LabelFrame(top, text="Call and put", padding=8)
        clauses.grid(row=0, column=1, sticky="nsew", padx=6)
        self._check(clauses, 0, "has_call", "Issuer call", self._on_clause_toggle)
        for i, f in enumerate(CALL_FIELDS):
            self._entry(clauses, i + 1, f)
        ttk.Label(clauses, text="(empty trigger = hard call)", foreground=INK_2).grid(
            row=len(CALL_FIELDS) + 1, column=0, columnspan=3, sticky="w"
        )
        r0 = len(CALL_FIELDS) + 2
        self._check(clauses, r0, "has_put", "Holder put", self._on_clause_toggle)
        for i, f in enumerate(PUT_FIELDS):
            self._entry(clauses, r0 + 1 + i, f)

        market = ttk.LabelFrame(top, text="Market", padding=8)
        market.grid(row=0, column=2, sticky="nsew", padx=6)
        for i, f in enumerate(MARKET_FIELDS):
            self._entry(market, i, f)
        ttk.Separator(market).grid(
            row=len(MARKET_FIELDS), column=0, columnspan=3, sticky="ew", pady=8
        )
        preset = self._combo(market, len(MARKET_FIELDS) + 1, "preset", "Example", list(PRESETS))
        preset.bind("<<ComboboxSelected>>", lambda _e: self._load_preset(self.vars["preset"].get()))
        ttk.Label(market, text="Loads an example contract and market.", foreground=INK_2).grid(
            row=len(MARKET_FIELDS) + 2, column=0, columnspan=3, sticky="w"
        )

        self._build_model(top, column=3)

    def _build_model(self, top: ttk.Frame, column: int) -> None:
        """Model choice, numerical settings and the Price / Greeks buttons."""
        model = ttk.LabelFrame(top, text="Pricing model", padding=8)
        model.grid(row=0, column=column, sticky="nsew", padx=(6, 0))
        model.columnconfigure(1, weight=1)
        box = self._combo(model, 0, "model", "Model", [m.value for m in Model])
        self.vars["model"].set(Model.TF_PDE.value)
        box.bind("<<ComboboxSelected>>", lambda _e: self._on_model_change())
        self._entry(model, 1, Field("n_steps", "Tree steps N"))
        self.disc_box = self._combo(
            model, 2, "discounting", "Discounting", [d.value for d in SINGLE_FACTOR_DISCOUNTING]
        )
        self.tf_box = self._combo(
            model, 3, "call_treatment", "TF call treatment", [c.value for c in CallTreatment]
        )
        self._entry(model, 4, Field("n_space", "PDE space nodes"))
        self._entry(model, 5, Field("n_time", "PDE time steps"))
        self.cons_box = self._combo(
            model, 6, "constraints", "PDE constraints", [c.value for c in ConstraintMethod]
        )
        for i, f in enumerate(HAZARD_FIELDS):
            self._entry(model, 7 + i, f)
        self.basis_box = self._combo(
            model, 10, "recovery_basis", "Recovery basis", [b.value for b in RecoveryBasis]
        )
        self._entry(model, 11, Field("n_paths", "Monte Carlo paths"))
        self._check(model, 12, "trading_days", "MC: triggers on 20 of 30 trading days", None)
        self._check(model, 13, "smoothing", "Smooth the last tree step", None)
        self._check(model, 14, "profiles", "Greek profiles against S", None)
        self.vars["n_paths"].set(str(ModelSpec().n_paths))
        self.flags["trading_days"].set(True)
        self.flags["smoothing"].set(True)
        self.flags["profiles"].set(True)
        self.vars["n_steps"].set("1000")
        defaults = ModelSpec()
        self.vars["constraints"].set(defaults.constraints.value)
        self.vars["call_treatment"].set(defaults.call_treatment.value)
        self.vars["discounting"].set(defaults.discounting.value)
        self.vars["n_space"].set("800")
        self.vars["n_time"].set("500")
        self.vars["eta"].set(f"{defaults.eta:g}")
        self.vars["recovery"].set(f"{defaults.recovery * 100:g}")
        self.vars["alpha"].set(f"{defaults.alpha:g}")
        self.vars["recovery_basis"].set(defaults.recovery_basis.value)

        buttons = ttk.Frame(model)
        buttons.grid(row=15, column=0, columnspan=3, sticky="ew", pady=(10, 0))
        buttons.columnconfigure(0, weight=1)
        buttons.columnconfigure(1, weight=1)
        self.price_btn = ttk.Button(buttons, text="Price", command=self._on_price)
        self.price_btn.grid(row=0, column=0, sticky="ew", padx=(0, 4), ipady=4)
        self.greeks_btn = ttk.Button(
            buttons, text="Greeks", command=self._on_greeks, state="disabled"
        )
        self.greeks_btn.grid(row=0, column=1, sticky="ew", padx=(4, 0), ipady=4)
        self.root.bind("<Return>", lambda _e: self._on_price())

    def _build_results(self, bottom: ttk.Frame) -> None:
        frame = ttk.LabelFrame(bottom, text="Pricing result", padding=8)
        frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        frame.rowconfigure(1, weight=1)
        frame.columnconfigure(0, weight=1)
        self.price_label = ttk.Label(frame, text="—", style="Big.TLabel")
        self.price_label.grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.results = ttk.Treeview(frame, columns=("value",), show="tree headings")
        self.results.heading("#0", text="Quantity")
        self.results.heading("value", text="Value")
        self.results.column("#0", width=280)
        self.results.column("value", width=260, anchor="e")
        self.results.tag_configure("section", font=("TkDefaultFont", 12, "bold"))
        self.results.grid(row=1, column=0, sticky="nsew")
        sb = ttk.Scrollbar(frame, orient="vertical", command=self.results.yview)
        sb.grid(row=1, column=1, sticky="ns")
        self.results.configure(yscrollcommand=sb.set)

    def _build_greeks(self, bottom: ttk.Frame) -> None:
        frame = ttk.LabelFrame(bottom, text="Greeks", padding=8)
        frame.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        self.tabs = ttk.Notebook(frame)
        self.tabs.grid(row=0, column=0, sticky="nsew")

        summary = ttk.Frame(self.tabs, padding=6)
        summary.rowconfigure(1, weight=1)
        summary.columnconfigure(0, weight=1)
        self.engine_label = ttk.Label(summary, text="Price the bond, then press Greeks.")
        self.engine_label.grid(row=0, column=0, sticky="w", pady=(0, 6))
        self.summary = ttk.Treeview(summary, columns=("name", "value", "unit"), show="headings")
        for col, text, w in (
            ("name", "Greek", 170),
            ("value", "Value", 120),
            ("unit", "Unit", 230),
        ):
            self.summary.heading(col, text=text)
            self.summary.column(col, width=w, anchor="e" if col == "value" else "w")
        self.summary.grid(row=1, column=0, sticky="nsew")
        self.tabs.add(summary, text="Summary")

        self.greek_tabs: dict[str, tuple[ttk.Label, Figure, FigureCanvasTkAgg]] = {}
        for info in GREEKS_INFO:
            self.greek_tabs[info.key] = self._greek_tab(info)
        self._build_hedging_tab()
        self._enable_greek_tabs(False)

    def _enable_greek_tabs(self, on: bool) -> None:
        """Open the Greek tabs once Greeks are computed (Summary and Hedging stay open)."""
        for tab in self.tabs.tabs()[1 : 1 + len(GREEKS_INFO)]:
            self.tabs.tab(tab, state="normal" if on else "disabled")

    def _build_hedging_tab(self) -> None:
        """Build the tab: settings, *Simulate hedge* and a one-line summary.

        The bottom panel is short on a laptop screen, so the chart and the attribution
        table open in a results window (:meth:`_hedge_window`).
        """
        tab = ttk.Frame(self.tabs, padding=6)
        tab.columnconfigure(4, weight=1)
        for side, fields in enumerate(
            (HEDGE_FIELDS_LEFT, HEDGE_FIELDS_RIGHT, HEDGE_FIELDS_SCENARIO)
        ):
            col = ttk.Frame(tab)
            col.grid(row=0, column=side, sticky="nw", padx=(0, 12))
            for i, f in enumerate(fields):
                self._entry(col, i, f)
        side_col = ttk.Frame(tab)
        side_col.grid(row=0, column=3, sticky="nw")
        self._combo(side_col, 0, "hedge_rebalancing", "Rebalancing", list(REBALANCING))
        self._check(side_col, 1, "hedge_default", "Simulate defaults\n(hedge model, MC)", None)
        self._check(side_col, 2, "hedge_heston", "Heston world\n(Heston volatility)", None)
        self.hedge_btn = ttk.Button(
            side_col, text="Simulate hedge", command=self._on_hedge, state="disabled"
        )
        self.hedge_btn.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(6, 0), ipady=2)
        for key, val in (
            ("hedge_horizon", "1"),
            ("hedge_paths", "2000"),
            ("hedge_seed", "1"),
            ("hedge_cost", "0"),
            ("hedge_ratio", "100"),
            ("hedge_funding", "0"),
            ("hedge_shock", "0"),
        ):
            self.vars[key].set(val)
        self.hedge_info = ttk.Label(
            tab,
            text="Price the bond, then simulate: long the bond, short Δ shares, P&L by path.",
            foreground=INK_2,
            wraplength=640,
            justify="left",
        )
        self.hedge_info.grid(row=1, column=0, columnspan=5, sticky="w", pady=(6, 0))
        self.hedge_win: tk.Toplevel | None = None
        self.hedge_fig: Figure
        self.hedge_canvas: FigureCanvasTkAgg
        self.hedge_tree: ttk.Treeview
        self.tabs.add(tab, text="Hedging")

    def _hedge_window(self) -> tuple[Figure, FigureCanvasTkAgg, ttk.Treeview]:
        """Return the results window widgets (created again if it was closed)."""
        if self.hedge_win is not None and self.hedge_win.winfo_exists():
            self.hedge_win.deiconify()
            self.hedge_win.lift()
            return self.hedge_fig, self.hedge_canvas, self.hedge_tree
        win = tk.Toplevel(self.root)
        win.title("Delta-hedge simulation")
        height = min(760, self.root.winfo_screenheight() - 120)
        win.geometry(f"900x{height}+60+60")
        win.columnconfigure(0, weight=1)
        win.rowconfigure(0, weight=3)
        win.rowconfigure(1, weight=2)
        self.hedge_fig = Figure(figsize=(8, 3.2), dpi=100)
        self.hedge_canvas = FigureCanvasTkAgg(self.hedge_fig, master=win)
        self.hedge_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        frame = ttk.Frame(win, padding=(8, 0, 8, 8))
        frame.grid(row=1, column=0, sticky="nsew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)
        tree = ttk.Treeview(frame, columns=("value",), show="tree headings")
        tree.heading("#0", text="Quantity")
        tree.heading("value", text="Value")
        tree.column("#0", width=380)
        tree.column("value", width=260, anchor="e")
        tree.tag_configure("section", font=("TkDefaultFont", 12, "bold"))
        tree.grid(row=0, column=0, sticky="nsew")
        sb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        sb.grid(row=0, column=1, sticky="ns")
        tree.configure(yscrollcommand=sb.set)
        self.hedge_win, self.hedge_tree = win, tree
        return self.hedge_fig, self.hedge_canvas, tree

    def _greek_tab(self, info: GreekInfo) -> tuple[ttk.Label, Figure, FigureCanvasTkAgg]:
        tab = ttk.Frame(self.tabs, padding=6)
        tab.rowconfigure(2, weight=1)
        tab.columnconfigure(0, weight=1)
        big = ttk.Label(tab, text="—", style="Big.TLabel")
        big.grid(row=0, column=0, sticky="w")
        ttk.Label(tab, text=f"{info.unit} — {info.definition}", foreground=INK_2).grid(
            row=1, column=0, sticky="w", pady=(0, 4)
        )
        fig = Figure(figsize=(5, 2.6), dpi=100)
        canvas = FigureCanvasTkAgg(fig, master=tab)
        canvas.get_tk_widget().grid(row=2, column=0, sticky="nsew")
        self.tabs.add(tab, text=info.title)
        return big, fig, canvas

    # ------------------------------------------------------------------ inputs

    def _set(self, key: str, x: float | None, percent: bool = False) -> None:
        self.vars[key].set("" if x is None else f"{x * 100 if percent else x:g}")

    def _load_preset(self, name: str) -> None:
        contract, market = PRESETS[name]
        self.vars["preset"].set(name)
        for f in (*CONTRACT_FIELDS, *CALL_FIELDS, *PUT_FIELDS):
            self._set(f.key, getattr(contract, f.key), f.percent)
        for f in MARKET_FIELDS:
            self._set(f.key, getattr(market, f.key), f.percent)
        self.vars["coupon_frequency"].set(str(contract.coupon_frequency))
        for key in ("european", "accrued_on_conversion", "has_call", "has_put"):
            self.flags[key].set(bool(getattr(contract, key)))
        self._on_clause_toggle()

    def _read(self, f: Field, optional: bool = False) -> float | None:
        text = self.vars[f.key].get().strip().replace(",", ".")
        if not text:
            if optional:
                return None
            raise InputError(f"“{f.label}” is empty.")
        try:
            x = float(text)
        except ValueError as exc:
            raise InputError(f"“{f.label}”: “{text}” is not a number.") from exc
        return x / 100.0 if f.percent else x

    def _num(self, f: Field) -> float:
        x = self._read(f)
        assert x is not None
        return x

    def _int(self, key: str, label: str) -> int:
        x = self._num(Field(key, label))
        if x != int(x) or x < 1:
            raise InputError(f"“{label}” must be a positive whole number.")
        return int(x)

    def _inputs(self) -> tuple[ContractInputs, MarketInputs, ModelSpec]:
        f = {x.key: x for x in (*CONTRACT_FIELDS, *CALL_FIELDS, *PUT_FIELDS)}
        has_call, has_put = self.flags["has_call"].get(), self.flags["has_put"].get()
        contract = ContractInputs(
            face=self._num(f["face"]),
            maturity=self._num(f["maturity"]),
            conversion_ratio=self._num(f["conversion_ratio"]),
            coupon_rate=self._num(f["coupon_rate"]),
            coupon_frequency=int(self.vars["coupon_frequency"].get()),
            european=self.flags["european"].get(),
            accrued_on_conversion=self.flags["accrued_on_conversion"].get(),
            has_call=has_call,
            call_start=self._num(f["call_start"]) if has_call else 0.0,
            call_end=self._num(f["call_end"]) if has_call else 0.0,
            call_price=self._num(f["call_price"]) if has_call else 1.0,
            call_trigger=self._read(f["call_trigger"], optional=True) if has_call else None,
            has_put=has_put,
            put_date=self._num(f["put_date"]) if has_put else 0.0,
            put_price=self._num(f["put_price"]) if has_put else 1.0,
        )
        market = MarketInputs(**{x.key: self._num(x) for x in MARKET_FIELDS})
        return contract, market, self._model_spec()

    def _build(self) -> tuple[ConvertibleBond, MarketData, ModelSpec]:
        """Return the validated contract, market and model of the form."""
        contract, market, spec = self._inputs()
        return contract.to_bond(), market.to_market(), spec

    def _model_spec(self) -> ModelSpec:
        """Model choice and settings from the model frame."""
        model = Model(self.vars["model"].get())
        return ModelSpec(
            model=model,
            n_steps=self._int("n_steps", "Tree steps N") if model in TREE_MODELS else 1000,
            discounting=Discounting(self.vars["discounting"].get()),
            smoothing=self.flags["smoothing"].get(),
            call_treatment=CallTreatment(self.vars["call_treatment"].get()),
            n_space=self._int("n_space", "PDE space nodes") if model in PDE_MODELS else 800,
            n_time=self._int("n_time", "PDE time steps") if model in PDE_MODELS else 500,
            constraints=ConstraintMethod(self.vars["constraints"].get()),
            n_paths=(
                self._int("n_paths", "Monte Carlo paths") if model is Model.MONTE_CARLO else 20_000
            ),
            trading_days=self.flags["trading_days"].get(),
            **self._hazard_inputs(model),
        )

    def _hazard_inputs(self, model: Model) -> dict[str, Any]:
        if model not in HAZARD_MODELS:
            return {}
        f = {x.key: x for x in HAZARD_FIELDS}
        return {
            "eta": self._num(f["eta"]),
            "recovery": self._num(f["recovery"]),
            "alpha": self._num(f["alpha"]),
            "recovery_basis": (
                RecoveryBasis.FACE  # the Monte Carlo pricer supports the face basis only
                if model is Model.MONTE_CARLO
                else RecoveryBasis(self.vars["recovery_basis"].get())
            ),
        }

    def _on_clause_toggle(self) -> None:
        for flag, group in (("has_call", CALL_FIELDS), ("has_put", PUT_FIELDS)):
            state: Literal["normal", "disabled"] = (
                "normal" if self.flags[flag].get() else "disabled"
            )
            for f in group:
                self.entries[f.key].configure(state=state)

    def _on_model_change(self) -> None:
        m = Model(self.vars["model"].get())
        on = {
            "n_steps": m in TREE_MODELS,
            "n_space": m in PDE_MODELS,
            "n_time": m in PDE_MODELS,
            "n_paths": m is Model.MONTE_CARLO,
            **{f.key: m in HAZARD_MODELS for f in HAZARD_FIELDS},
        }
        for key, enabled in on.items():
            self.entries[key].configure(state="normal" if enabled else "disabled")
        self.disc_box.configure(
            state="readonly" if m in (Model.CRR, Model.TRINOMIAL) else "disabled"
        )
        self.tf_box.configure(state="readonly" if m in TF_MODELS else "disabled")
        self.cons_box.configure(state="readonly" if m is Model.TF_PDE else "disabled")
        self.basis_box.configure(state="readonly" if m is Model.HAZARD_PDE else "disabled")
        if m is Model.MONTE_CARLO:
            self.flags["profiles"].set(False)  # 13 spots x 9 Monte Carlo prices: too slow

    # ------------------------------------------------------------------ actions

    def _set_busy(self, busy: bool, message: str = "") -> None:
        self.busy = busy
        self.price_btn.configure(state="disabled" if busy else "normal")
        can_greeks = not busy and self.valuation is not None
        self.greeks_btn.configure(state="normal" if can_greeks else "disabled")
        self.hedge_btn.configure(state="normal" if can_greeks else "disabled")
        self.root.configure(cursor="watch" if busy else "")
        if message:
            self.status.set(message)

    def _run(self, kind: str, work: Callable[[], Any]) -> None:
        def target() -> None:
            try:
                self.events.put((kind, work()))
            except Exception as exc:  # reported in the GUI, never swallowed
                self.events.put(("error", exc))

        threading.Thread(target=target, daemon=True).start()

    def _on_price(self) -> None:
        if self.busy:
            return
        try:
            bond, mkt, spec = self._build()
        except Exception as exc:
            messagebox.showerror("Invalid input", str(exc), parent=self.root)
            return
        self.valuation = None
        self._clear_greeks()
        self._set_busy(True, f"Pricing with {spec.model.value}…")
        self._run("priced", lambda: value(bond, mkt, spec))

    def _on_greeks(self) -> None:
        if self.busy or self.valuation is None:
            return
        v = self.valuation
        self._clear_greeks()
        self._set_busy(True, "Computing Greeks…")
        self._run("greeks", lambda: greeks(v.bond, v.market, v.spec))

    def _hedge_purchase_price(self) -> float | None:
        """Dirty purchase price when the field is blank (``None``: the model price)."""
        return None

    def _hedge_inputs(self) -> HedgeInputs:
        f = {x.key: x for x in (*HEDGE_FIELDS_LEFT, *HEDGE_FIELDS_RIGHT, *HEDGE_FIELDS_SCENARIO)}
        price = self._read(f["hedge_price"], optional=True)
        return HedgeInputs(
            realised_vol=self._num(f["hedge_vol"]),
            horizon=self._num(f["hedge_horizon"]),
            rebalancing=self.vars["hedge_rebalancing"].get(),
            n_paths=self._int("hedge_paths", "Paths"),
            cost_bps=self._num(f["hedge_cost"]),
            funding_spread=self._num(f["hedge_funding"]),
            hedge_ratio=self._num(f["hedge_ratio"]),
            with_default=self.flags["hedge_default"].get(),
            seed=self._int("hedge_seed", "Seed"),
            purchase_price=price if price is not None else self._hedge_purchase_price(),
            drift=self._read(f["hedge_drift"], optional=True),
            vol_shock=self._read(f["hedge_shock"], optional=True) or 0.0,
            shock_time=self._read(f["hedge_shock_t"], optional=True),
            realised_vol_after=self._read(f["hedge_vol_after"], optional=True),
            heston_world=self.flags["hedge_heston"].get(),
        )

    def _on_hedge(self) -> None:
        if self.busy or self.valuation is None:
            return
        v = self.valuation
        try:
            inputs = self._hedge_inputs()
        except Exception as exc:
            messagebox.showerror("Invalid input", str(exc), parent=self.root)
            return
        self.tabs.select(self.tabs.tabs()[-1])
        self._set_busy(True, f"Simulating the delta hedge on {inputs.n_paths} paths…")
        self._run("hedged", lambda: simulate_hedge(v.bond, v.market, v.spec, inputs))

    def _start_profiles(self) -> None:
        v = self.valuation
        assert v is not None
        spots = profile_spots(v.market.spot)

        def progress(i: int, n: int) -> None:
            self.events.put(("progress", (i, n)))

        self._set_busy(True, "Computing Greek profiles against S…")
        self._run(
            "profiles", lambda: (spots, greek_profile(v.bond, v.market, v.spec, spots, progress))
        )

    # ------------------------------------------------------------------ events

    def _poll(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                self._handle(kind, payload)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _handle(self, kind: str, payload: Any) -> None:
        if kind == "error":
            self._set_busy(False, "Error.")
            messagebox.showerror("Computation error", str(payload), parent=self.root)
        elif kind == "priced":
            self.valuation = payload
            # the realised vol follows the pricing vol until the user types another one
            typed = self.vars["hedge_vol"].get().strip()
            if typed in ("", self._hedge_auto_vol):
                self._set("hedge_vol", payload.market.volatility, percent=True)
                self._hedge_auto_vol = self.vars["hedge_vol"].get().strip()
            self._show_valuation(payload)
            self._set_busy(
                False, f"Priced in {payload.seconds:.2f} s. Press Greeks for sensitivities."
            )
        elif kind == "greeks":
            self._show_greeks(payload)
            if self.flags["profiles"].get():
                self._start_profiles()
            else:
                self._set_busy(False, "Greeks computed.")
        elif kind == "progress":
            i, n = payload
            self.status.set(f"Computing Greek profiles against S… {i}/{n}")
        elif kind == "profiles":
            spots, profile = payload
            self._show_profiles(spots, profile)
            self._set_busy(False, "Greeks and profiles computed.")
        elif kind == "hedged":
            self._show_hedge(payload)
            self._set_busy(False, f"Hedge simulated in {payload.seconds:.1f} s.")

    # ------------------------------------------------------------------ display

    def _show_valuation(self, v: Valuation) -> None:
        self.price_label.configure(text=f"{v.result.price:.4f}   ({v.spec.model.value})")
        self.results.delete(*self.results.get_children())
        for title, rows in v.sections():
            if not rows:
                continue
            parent = self.results.insert("", "end", text=title, open=True, tags=("section",))
            for label, val in rows:
                self.results.insert(parent, "end", text=label, values=(val,))

    def _clear_greeks(self) -> None:
        self.summary.delete(*self.summary.get_children())
        self.engine_label.configure(text="Price the bond, then press Greeks.")
        for big, fig, canvas in self.greek_tabs.values():
            big.configure(text="—")
            fig.clear()
            canvas.draw_idle()
        self._enable_greek_tabs(False)

    def _show_greeks(self, g: Greeks) -> None:
        v = self.valuation
        assert v is not None
        self._enable_greek_tabs(True)
        self.engine_label.configure(
            text=f"{v.spec.model.value} — engine: {ENGINE[v.spec.model]}, at S = {v.market.spot:g}"
        )
        noisy = v.spec.model is Model.MONTE_CARLO
        for name, val, unit in greek_rows(g, v.bond, v.market, noisy_gamma=noisy):
            self.summary.insert("", "end", values=(name, val, unit))
        for info in GREEKS_INFO:
            big, _, _ = self.greek_tabs[info.key]
            text = f"{getattr(g, info.key):.6f}"
            if info.key == "delta":
                pct = delta_percent(g.delta, v.bond)
                text += f"   ({pct:.2%} of the conversion shares)"
            big.configure(text=text)

    def _show_profiles(self, spots: list[float], profile: list[Greeks]) -> None:
        v = self.valuation
        assert v is not None
        s0 = v.market.spot
        for info in GREEKS_INFO:
            _, fig, canvas = self.greek_tabs[info.key]
            fig.clear()
            ax = fig.add_subplot(111)
            ys = [getattr(g, info.key) for g in profile]
            ax.plot(spots, ys, color=BLUE, linewidth=2, marker="o", markersize=4)
            ax.axvline(s0, color=INK_2, linestyle="--", linewidth=1)
            ax.annotate(
                "current S",
                (s0, max(ys)),
                color=INK_2,
                fontsize=8,
                ha="left",
                xytext=(4, 0),
                textcoords="offset points",
            )
            ax.set_title(f"{info.title} against the share price", loc="left", fontsize=10)
            ax.set_xlabel("share price S", color=INK_2, fontsize=9)
            ax.set_ylabel(info.unit, color=INK_2, fontsize=9)
            if info.key == "delta":
                kappa = v.bond.conversion_ratio

                def to_pct(d: Any, k: float = kappa) -> Any:
                    return d / k * 100.0

                def from_pct(p: Any, k: float = kappa) -> Any:
                    return p * k / 100.0

                pct_axis = ax.secondary_yaxis("right", functions=(to_pct, from_pct))
                pct_axis.set_ylabel("% of conversion shares (Δ/κ)", color=INK_2, fontsize=9)
                pct_axis.tick_params(labelsize=8, colors=INK_2)
            ax.grid(True, color=GRID, linewidth=0.8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=8, colors=INK_2)
            fig.tight_layout()
            canvas.draw_idle()

    def _show_hedge(self, r: HedgeReport) -> None:
        pnl = dict(dict(r.rows)["P&L at the horizon (discounted to today)"])
        be = dict(dict(r.rows)["Break-even today"])
        self.hedge_info.configure(
            text=(
                f"P&L {pnl['Mean ± standard error']} (std {pnl['Standard deviation']}), "
                f"break-even vol {be['Break-even volatility']}. "
                f"Value surface: {r.surface_model}; chart and attribution in the results window."
            )
        )
        fig, canvas, tree = self._hedge_window()
        tree.delete(*tree.get_children())
        for title, rows in r.rows:
            if not rows:
                continue
            parent = tree.insert("", "end", text=title, open=True, tags=("section",))
            for label, val in rows:
                tree.insert(parent, "end", text=label, values=(val,))
        fig.clear()
        ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [3, 2]})
        q05, q50, q95, mean = r.mtm_bands
        ax1.fill_between(r.times, q05, q95, color=BLUE, alpha=0.18, linewidth=0, label="5–95%")
        ax1.plot(r.times, q50, color=BLUE, linewidth=2, label="median")
        ax1.plot(r.times, mean, color=INK_2, linewidth=1, linestyle="--", label="mean")
        ax1.axhline(0.0, color=INK_2, linewidth=0.8)
        ax1.set_title("Book value over time (discounted)", loc="left", fontsize=10)
        ax1.set_xlabel("years", color=INK_2, fontsize=9)
        ax1.legend(fontsize=8, frameon=False, loc="upper left")
        ax2.hist(r.final_pnl, bins=40, color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.5)
        ax2.axvline(float(r.final_pnl.mean()), color=INK_2, linestyle="--", linewidth=1)
        ax2.set_title("Final P&L by path", loc="left", fontsize=10)
        ax2.set_yticks([])
        for ax in (ax1, ax2):
            ax.grid(True, color=GRID, linewidth=0.8)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(labelsize=8, colors=INK_2)
        fig.tight_layout()
        canvas.draw_idle()


def main() -> None:
    """Launch the GUI."""
    root = tk.Tk()
    PricerApp(root)
    root.mainloop()


__all__ = ["PricerApp", "main"]
