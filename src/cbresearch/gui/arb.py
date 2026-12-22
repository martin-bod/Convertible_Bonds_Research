"""*CB Pricer Arb*: price the real convertibles of ``library/`` against the market.

Same model choice, result panel and Greeks as :mod:`cbresearch.gui.app`, but the
contract comes from a term sheet picked in a drop-down list and the market from
a saved or freshly downloaded snapshot (Yahoo Finance + FRED). An optional
market price gives the richness, the implied volatility and the implied credit
spread.

Run with ``python -m cbresearch.gui.arb``.
"""

import tkinter as tk
from dataclasses import replace
from datetime import date
from pathlib import Path
from tkinter import messagebox, simpledialog, ttk
from typing import Any

from cbresearch.calibration.heston import HestonCalibration
from cbresearch.gui.app import INK_2, MARKET_FIELDS, Field, InputError, PricerApp
from cbresearch.gui.library_service import (
    CONVERSION_MODES,
    DIVIDEND_MODES,
    RATE_MODE_ALIASES,
    RATE_MODES,
    VOL_CHOICES,
    Comparison,
    JointFit,
    bond_at,
    bond_choices,
    calibrate,
    compare,
    credit_delta_rows,
    curve_market,
    discrete_dividends,
    download_snapshot,
    heston_default_calibration,
    heston_default_rows,
    heston_market,
    heston_rows,
    input_gaps,
    joint_calibration,
    joint_rows,
    local_vol_market,
    market_inputs,
    saved_snapshots,
    snapshot_rows,
    term_rows,
    uses_discrete_dividends,
    uses_heston,
    uses_local_vol,
    uses_rate_curve,
    verify_map,
)
from cbresearch.gui.param_sets import (
    ParamSet,
    default_model,
    delete_param_set,
    list_param_sets,
    load_param_set,
    save_param_set,
)
from cbresearch.gui.service import MarketInputs, Model, ModelSpec
from cbresearch.instruments import ConvertibleBond
from cbresearch.instruments.library import TermSheet, load_terms
from cbresearch.market import MarketData
from cbresearch.market.yahoo import MarketSnapshot
from cbresearch.pricing.credit.default_model import RecoveryBasis

YELLOW = "#ffe066"
"""Highlight of the fields to verify in the documents or to enter by hand."""
MARKET_PRICE = Field("market_price", "Market price (clean)", "per 100, optional")
NO_SNAPSHOT = "(none — enter the market by hand)"
NO_SET = "(new — not saved yet)"
SNAPSHOT_FIELDS = ("spot", "volatility", "rate", "dividend_yield", "credit_spread")
"""Market fields a snapshot fills; the borrow cost too when the snapshot has puts."""


class ArbApp(PricerApp):
    """Main window of the library pricer."""

    def __init__(self, root: tk.Tk) -> None:
        self.bonds = bond_choices()
        self.terms: TermSheet | None = None
        self.snapshot: MarketSnapshot | None = None
        self.snapshot_files: dict[str, Path] = {}
        self.market_price: float | None = None
        self.entry_colors: dict[str, tuple[str, str]] = {}
        self.heston_fit: HestonCalibration | None = None
        """Heston + default fit of the current snapshot (``None``: the pure Heston fit)."""
        super().__init__(root)
        root.title("cbresearch — CB Pricer Arb (library of real convertibles)")
        self.status.set("Pick a convertible, check the market data and press Price.")

    # ------------------------------------------------------------------ building

    def _entry(self, parent: tk.Misc, row: int, f: Field) -> None:
        """Classic Tk entry: unlike ttk on macOS it can show a yellow background."""
        label = ttk.Label(parent, text=f.label)
        label.grid(row=row, column=0, sticky="w", pady=2)
        self.labels[f.key] = label
        var = self.vars.setdefault(f.key, tk.StringVar())
        entry = tk.Entry(parent, textvariable=var, width=11, justify="right")
        entry.grid(row=row, column=1, sticky="ew", padx=4, pady=2)
        ttk.Label(parent, text=f.unit, foreground=INK_2).grid(row=row, column=2, sticky="w")
        self.entries[f.key] = entry
        self.entry_colors[f.key] = (entry.cget("background"), entry.cget("foreground"))

    def _info_tree(self, parent: tk.Misc, row: int, height: int) -> ttk.Treeview:
        tree = ttk.Treeview(parent, columns=("value",), show="tree", height=height)
        tree.column("#0", width=150)
        tree.column("value", width=190, anchor="w")
        tree.grid(row=row, column=0, columnspan=3, sticky="nsew", pady=(6, 0))
        return tree

    def _build_inputs(self, outer: ttk.Frame) -> None:
        top = ttk.Frame(outer)
        top.grid(row=0, column=0, sticky="nsew")
        for c in range(4):
            top.columnconfigure(c, weight=1, uniform="inputs")
        top.rowconfigure(0, weight=1)

        style = ttk.Style(self.root)
        self.label_texts: dict[str, str] = {}
        # the theme's label colour (macOS: white in dark mode, black in light mode)
        self.label_text = str(style.lookup("TLabel", "foreground")) or "black"

        bond = ttk.LabelFrame(top, text="Convertible (library)", padding=8)
        bond.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        bond.columnconfigure(1, weight=1)
        bond.rowconfigure(3, weight=1)
        names = list(self.bonds) or ["(library/terms is empty)"]
        box = self._combo(bond, 0, "bond", "Bond", names)
        box.bind("<<ComboboxSelected>>", lambda _e: self._on_bond_change())
        self._entry(bond, 1, Field("valuation_date", "Valuation date", "YYYY-MM-DD"))
        self._combo(bond, 2, "conversion_mode", "Conversion", list(CONVERSION_MODES))
        self.terms_tree = self._info_tree(bond, 3, 9)
        self.terms_tree.tag_configure("verify", background=YELLOW, foreground="black")
        self.terms_tree.tag_configure("section", font=("TkDefaultFont", 12, "bold"))
        legend = ttk.Frame(bond)
        legend.grid(row=4, column=0, columnspan=3, sticky="w", pady=(4, 0))
        tk.Label(legend, text="    ", background=YELLOW).pack(side="left")
        ttk.Label(
            legend,
            text=" to verify in the documents or to enter by hand (details below)",
            foreground=INK_2,
        ).pack(side="left")

        data = ttk.LabelFrame(top, text="Parameter sets and market data", padding=8)
        data.grid(row=0, column=1, sticky="nsew", padx=6)
        data.columnconfigure(1, weight=1)
        data.rowconfigure(12, weight=1)
        self.set_box = self._combo(data, 0, "param_set", "Parameter set", [NO_SET])
        buttons = ttk.Frame(data)
        buttons.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(2, 0))
        self.set_buttons = []
        for i, (text, command) in enumerate(
            (
                ("Load", self._on_load_set),
                ("Save", self._on_save_set),
                ("Save as…", self._on_save_set_as),
                ("Delete", self._on_delete_set),
            )
        ):
            buttons.columnconfigure(i, weight=1)
            b = ttk.Button(buttons, text=text, command=command)
            b.grid(row=0, column=i, sticky="ew", padx=1)
            self.set_buttons.append(b)
        ttk.Label(data, text="Note").grid(row=2, column=0, sticky="w", pady=2)
        self.vars["note"] = tk.StringVar()
        ttk.Entry(data, textvariable=self.vars["note"]).grid(
            row=2, column=1, columnspan=2, sticky="ew", padx=4, pady=2
        )
        self.set_info = tk.StringVar(value="")
        ttk.Label(data, textvariable=self.set_info, foreground=INK_2).grid(
            row=3, column=0, columnspan=3, sticky="w"
        )
        ttk.Separator(data).grid(row=4, column=0, columnspan=3, sticky="ew", pady=6)
        self.snap_box = self._combo(data, 5, "snapshot", "Snapshot", [NO_SNAPSHOT])
        self.snap_box.bind("<<ComboboxSelected>>", lambda _e: self._on_snapshot_change())
        vol = self._combo(data, 6, "vol_choice", "Volatility", list(VOL_CHOICES))
        vol.bind("<<ComboboxSelected>>", lambda _e: self._fill_market())
        divs = self._combo(data, 7, "dividend_mode", "Dividends", list(DIVIDEND_MODES))
        divs.bind("<<ComboboxSelected>>", lambda _e: self._fill_market())
        self._combo(data, 8, "rate_mode", "Rates", list(RATE_MODES))
        self.download_btn = ttk.Button(
            data, text="Download today (Yahoo + FRED)", command=self._on_download
        )
        self.download_btn.grid(row=9, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        self.joint_btn = ttk.Button(
            data, text="Fit default to smile + spread", command=self._on_joint
        )
        self.joint_btn.grid(row=10, column=0, columnspan=3, sticky="ew", pady=(2, 0))
        self.credit_btn = ttk.Button(
            data,
            text="Credit Delta (α model)",
            command=self._on_credit_delta,
            state="disabled",
        )
        self.credit_btn.grid(row=11, column=0, columnspan=3, sticky="ew", pady=(2, 0))
        self.snap_tree = self._info_tree(data, 12, 5)

        market = ttk.LabelFrame(top, text="Market (snapshot or by hand)", padding=8)
        market.grid(row=0, column=2, sticky="nsew", padx=6)
        for i, f in enumerate(MARKET_FIELDS):
            self._entry(market, i, f)
        n = len(MARKET_FIELDS)
        ttk.Separator(market).grid(row=n, column=0, columnspan=3, sticky="ew", pady=8)
        self._entry(market, n + 1, MARKET_PRICE)
        ttk.Label(
            market,
            text="With a market price, Price also gives\nrich/cheap, implied vol and spread.",
            foreground=INK_2,
        ).grid(row=n + 2, column=0, columnspan=3, sticky="w")

        self._build_model(top, column=3)
        for key in ("borrow_cost", "market_price"):
            self.vars[key].trace_add("write", lambda *_a: self._refresh_verify())

    # ------------------------------------------------------------------ inputs

    def _load_preset(self, name: str) -> None:  # called once by PricerApp.__init__
        self._on_bond_change()

    def _fill_rows(self, tree: ttk.Treeview, rows: list[tuple[str, str]]) -> None:
        tree.delete(*tree.get_children())
        for label, val in rows:
            tree.insert("", "end", text=label, values=(val,))

    def _on_bond_change(self) -> None:
        bond_id = self.bonds.get(self.vars["bond"].get())
        if bond_id is None:
            return
        self.terms = load_terms(bond_id)
        self._apply_model(default_model(self.terms))
        self.vars["borrow_cost"].set("0")
        self.vars["market_price"].set("")
        self.vars["note"].set("")
        self._refresh_snapshots()
        self._refresh_sets()
        self._refresh_verify()

    def _refresh_verify(self) -> None:
        """Paint in yellow what is unchecked in the term sheet or still to enter by hand."""
        if self.terms is None:
            return
        vm = verify_map(self.terms)
        gaps = input_gaps(
            self.snapshot, self.vars["borrow_cost"].get(), self.vars["market_price"].get()
        )
        tree = self.terms_tree
        tree.delete(*tree.get_children())
        for label, val in term_rows(self.terms):
            flagged = label in vm.rows
            tree.insert("", "end", text=label, values=(val,), tags=("verify",) if flagged else ())
        if vm.items:
            head = tree.insert(
                "", "end", text=f"To verify ({len(vm.items)})", open=True, tags=("section",)
            )
            for item in vm.items:
                field, _, why = item.partition(":")
                tree.insert(
                    head, "end", text=field.strip(), values=(why.strip(),), tags=("verify",)
                )
        if gaps:
            head = tree.insert(
                "", "end", text=f"Input needed ({len(gaps)})", open=True, tags=("section",)
            )
            for key, why in gaps.items():
                tree.insert(head, "end", text=key, values=(why,), tags=("verify",))
        flagged_fields = set(vm.fields) | set(gaps)
        # macOS draws no background behind ttk labels: labels keep the theme colour,
        # the yellow goes on the entry boxes, and a ⚠ marks flagged drop-down menus
        for key, widget in self.labels.items():
            text = self.label_texts.setdefault(key, str(widget.cget("text")))
            marked = key in flagged_fields and key not in self.entry_colors
            widget.configure(foreground=self.label_text, text=f"⚠ {text}" if marked else text)
        for key, entry in self.entries.items():
            if not isinstance(entry, tk.Entry) or key not in self.entry_colors:
                continue
            background, foreground = self.entry_colors[key]
            if key in flagged_fields:
                background, foreground = YELLOW, "black"
            entry.configure(
                background=background, foreground=foreground, insertbackground=foreground
            )

    def _refresh_snapshots(self, select: Path | None = None) -> None:
        assert self.terms is not None
        files = saved_snapshots(self.terms.id)
        self.snapshot_files = {p.stem.removeprefix(f"{self.terms.id}_"): p for p in files}
        values = [*self.snapshot_files, NO_SNAPSHOT]
        self.snap_box.configure(values=values)
        chosen = values[0]
        if select is not None:
            chosen = select.stem.removeprefix(f"{self.terms.id}_")
        self.vars["snapshot"].set(chosen)
        self._on_snapshot_change()

    def _on_snapshot_change(self) -> None:
        path = self.snapshot_files.get(self.vars["snapshot"].get())
        if path is None:
            self.snapshot = None
            self._fill_rows(self.snap_tree, [("Source", "manual input")])
            self.vars["valuation_date"].set(date.today().isoformat())
            self._refresh_verify()
            return
        self.snapshot = MarketSnapshot.load(path)
        self.vars["valuation_date"].set(self.snapshot.as_of)
        self._fill_market()
        self._refresh_verify()

    def _fill_market(self) -> None:
        self.heston_fit = None  # a new snapshot or volatility choice drops the joint fit
        if self.snapshot is None or self.terms is None:
            return
        vol = VOL_CHOICES[self.vars["vol_choice"].get()]
        try:
            mode = DIVIDEND_MODES[self.vars["dividend_mode"].get()]
            values = market_inputs(self.snapshot, self.terms, vol, mode)
        except Exception as exc:
            messagebox.showerror("Market data", str(exc), parent=self.root)
            return
        implied_borrow = calibrate(self.snapshot).borrow_cost is not None
        for f in MARKET_FIELDS:
            if f.key in SNAPSHOT_FIELDS or (f.key == "borrow_cost" and implied_borrow):
                self._set(f.key, getattr(values, f.key), f.percent)
        self._fill_rows(self.snap_tree, self._snapshot_rows())

    def _snapshot_rows(self) -> list[tuple[str, str]]:
        """Snapshot details, with the Heston fit when the Heston mode is chosen."""
        assert self.snapshot is not None
        assert self.terms is not None
        rows = snapshot_rows(self.snapshot, self.terms)
        if uses_heston(self.snapshot, self.vars["vol_choice"].get()):
            rows += heston_rows(self.snapshot)  # calibrated once per snapshot (about 1 s)
        return rows

    def _build(self) -> tuple[ConvertibleBond, MarketData, ModelSpec]:
        if self.terms is None:
            raise InputError("Pick a convertible of the library.")
        text = self.vars["valuation_date"].get().strip()
        try:
            day = date.fromisoformat(text)
        except ValueError as exc:
            raise InputError(f"“Valuation date”: “{text}” is not YYYY-MM-DD.") from exc
        bond = bond_at(self.terms, day, self.vars["conversion_mode"].get())
        market = MarketInputs(**{x.key: self._num(x) for x in MARKET_FIELDS}).to_market()
        if self.snapshot is not None and uses_discrete_dividends(
            self.snapshot, self.vars["dividend_mode"].get()
        ):
            # cash dividends on top of the form's yield (set to 0 from the snapshot)
            schedule = discrete_dividends(self.snapshot, self.terms, day)
            market = replace(market, dividends=schedule)
        if self.snapshot is not None and uses_rate_curve(
            self.snapshot, self.vars["rate_mode"].get()
        ):
            # the snapshot's risk-free and credit curves, shifted to the form's rate and spread
            market = curve_market(market, self.snapshot, bond.maturity, day)
        if self.snapshot is not None and uses_local_vol(
            self.snapshot, self.vars["vol_choice"].get()
        ):
            # Dupire local vol of the calibrated surface, shifted to the form's σ
            market = local_vol_market(market, self.snapshot, self.terms, bond)
        if self.snapshot is not None and uses_heston(self.snapshot, self.vars["vol_choice"].get()):
            # Heston calibrated to the surface, level shifted to the form's σ (Monte Carlo)
            fitted = self.heston_fit.params if self.heston_fit is not None else None
            market = heston_market(market, self.snapshot, self.terms, fitted)
        self.market_price = self._read(MARKET_PRICE, optional=True)
        return bond, market, self._model_spec()

    # ------------------------------------------------------------------ parameter sets

    def _apply_model(self, spec: ModelSpec) -> None:
        """Show a model and its settings in the model frame."""
        self.vars["model"].set(spec.model.value)
        self.vars["n_steps"].set(str(spec.n_steps))
        self.vars["discounting"].set(spec.discounting.value)
        self.vars["call_treatment"].set(spec.call_treatment.value)
        self.vars["n_space"].set(str(spec.n_space))
        self.vars["n_time"].set(str(spec.n_time))
        self.vars["constraints"].set(spec.constraints.value)
        self.vars["eta"].set(f"{spec.eta:g}")
        self.vars["recovery"].set(f"{spec.recovery * 100:g}")
        self.vars["alpha"].set(f"{spec.alpha:g}")
        self.vars["recovery_basis"].set(spec.recovery_basis.value)
        self.flags["smoothing"].set(spec.smoothing)
        self._on_model_change()

    def _refresh_sets(self, select: str | None = None) -> None:
        assert self.terms is not None
        names = list_param_sets(self.terms.id)
        self.set_box.configure(values=[*names, NO_SET])
        self.vars["param_set"].set(select if select in names else NO_SET)
        self.set_info.set(
            f"{len(names)} saved set(s) in library/params/{self.terms.id}.json"
            if names
            else "No saved set yet: Save as… keeps the current inputs."
        )

    def _current_set(self, name: str) -> ParamSet:
        """Read the whole form into a parameter set (validated)."""
        _, market, spec = self._build()
        values = MarketInputs(
            spot=market.spot,
            volatility=market.volatility,
            rate=market.rate,
            dividend_yield=market.dividend_yield,
            credit_spread=market.credit_spread,
            borrow_cost=market.borrow_cost,
        )
        snapshot = self.vars["snapshot"].get()
        return ParamSet(
            name=name,
            valuation_date=self.vars["valuation_date"].get().strip(),
            market=values,
            model=spec,
            market_price=self.market_price,
            conversion_mode=self.vars["conversion_mode"].get(),
            vol_choice=self.vars["vol_choice"].get(),
            dividend_mode=self.vars["dividend_mode"].get(),
            rate_mode=self.vars["rate_mode"].get(),
            snapshot=None if snapshot == NO_SNAPSHOT else snapshot,
            note=self.vars["note"].get().strip(),
        )

    def _save(self, name: str) -> None:
        assert self.terms is not None
        try:
            params = self._current_set(name)
            path = save_param_set(self.terms.id, params)
        except Exception as exc:
            messagebox.showerror("Cannot save", str(exc), parent=self.root)
            return
        self._refresh_sets(select=name)
        self.status.set(f"Parameter set “{name}” saved in {path.name}.")

    def _on_save_set(self) -> None:
        name = self.vars["param_set"].get()
        if name == NO_SET:
            self._on_save_set_as()
        else:
            self._save(name)

    def _on_save_set_as(self) -> None:
        if self.terms is None:
            return
        name = simpledialog.askstring(
            "Save parameter set", "Name of the parameter set:", parent=self.root
        )
        if not name or not name.strip():
            return
        name = name.strip()
        if name in list_param_sets(self.terms.id) and not messagebox.askyesno(
            "Overwrite", f"Replace the saved set “{name}”?", parent=self.root
        ):
            return
        self._save(name)

    def _on_load_set(self) -> None:
        name = self.vars["param_set"].get()
        if self.terms is None or name == NO_SET:
            return
        try:
            params = load_param_set(self.terms.id, name)
        except Exception as exc:
            messagebox.showerror("Cannot load", str(exc), parent=self.root)
            return
        if params.snapshot in self.snapshot_files:
            self.vars["snapshot"].set(params.snapshot)
            self.snapshot = MarketSnapshot.load(self.snapshot_files[params.snapshot])
            self._fill_rows(self.snap_tree, self._snapshot_rows())
        else:
            self.vars["snapshot"].set(NO_SNAPSHOT)
            self.snapshot = None
            self._fill_rows(self.snap_tree, [("Source", "manual input")])
        self.vars["valuation_date"].set(params.valuation_date)
        for f in MARKET_FIELDS:
            self._set(f.key, getattr(params.market, f.key), f.percent)
        self._set(MARKET_PRICE.key, params.market_price)
        if params.conversion_mode in CONVERSION_MODES:
            self.vars["conversion_mode"].set(params.conversion_mode)
        if params.vol_choice in VOL_CHOICES:
            self.vars["vol_choice"].set(params.vol_choice)
        if params.dividend_mode in DIVIDEND_MODES:
            self.vars["dividend_mode"].set(params.dividend_mode)
        rate_mode = RATE_MODE_ALIASES.get(params.rate_mode, params.rate_mode)
        if rate_mode in RATE_MODES:
            self.vars["rate_mode"].set(rate_mode)
        self.vars["note"].set(params.note)
        self._apply_model(params.model)
        self._refresh_verify()
        self.set_info.set(f"Loaded “{name}”, saved {params.updated or 'n/a'}.")
        self.status.set(f"Parameter set “{name}” loaded. Press Price.")

    def _on_delete_set(self) -> None:
        name = self.vars["param_set"].get()
        if self.terms is None or name == NO_SET:
            return
        if not messagebox.askyesno("Delete", f"Delete the set “{name}”?", parent=self.root):
            return
        delete_param_set(self.terms.id, name)
        self._refresh_sets()
        self.status.set(f"Parameter set “{name}” deleted.")

    # ------------------------------------------------------------------ actions

    def _set_busy(self, busy: bool, message: str = "") -> None:
        super()._set_busy(busy, message)
        self.download_btn.configure(state="disabled" if busy else "normal")
        self.joint_btn.configure(state="disabled" if busy else "normal")
        priced = not busy and self.valuation is not None
        self.credit_btn.configure(state="normal" if priced else "disabled")
        for b in self.set_buttons:
            b.configure(state="disabled" if busy else "normal")

    def _on_download(self) -> None:
        if self.busy or self.terms is None:
            return
        terms = self.terms
        self._set_busy(True, f"Downloading market data for {terms.ticker}…")
        self._run("snapshot", lambda: download_snapshot(terms))

    def _on_joint(self) -> None:
        """Fit the default and the volatility to the snapshot's smile and spread.

        With the Heston volatility choice: Heston and a constant default intensity on
        every expiry; otherwise σ, p0 and α of the hedge model on one expiry.
        """
        if self.busy or self.terms is None:
            return
        if self.snapshot is None:
            messagebox.showinfo("Joint calibration", "Pick a snapshot first.", parent=self.root)
            return
        try:
            recovery = self._num(Field("recovery", "Recovery R", percent=True))
            spread = self._num(next(f for f in MARKET_FIELDS if f.key == "credit_spread"))
        except InputError as exc:
            messagebox.showerror("Invalid input", str(exc), parent=self.root)
            return
        if recovery <= 0.0:
            recovery = 0.4  # the TF default R = 0 means "not set" here
        snap, terms = self.snapshot, self.terms
        if uses_heston(snap, self.vars["vol_choice"].get()):
            self._set_busy(True, "Fitting Heston and the default to the surface and the spread…")
            self._run("joint", lambda: heston_default_calibration(snap, recovery, spread))
            return
        self._set_busy(True, "Fitting the hedge model to the option smile and the spread…")
        self._run("joint", lambda: joint_calibration(snap, terms, recovery, spread))

    def _on_credit_delta(self) -> None:
        """Split the Delta of the priced bond into its credit part (theory note 19)."""
        if self.busy or self.valuation is None:
            return
        v = self.valuation
        self._set_busy(True, "Splitting the Delta: TF, α = 0, α and the jump-aware hedges…")
        self._run("credit", lambda: credit_delta_rows(v.bond, v.market, v.spec))

    def _show_credit_delta(self, rows: list[tuple[str, str]]) -> None:
        """Put the credit Delta section at the top of the results."""
        parent = self.results.insert(
            "", 0, text="Credit Delta (α model)", open=True, tags=("section",)
        )
        for label, val in rows:
            self.results.insert(parent, "end", text=label, values=(val,))

    def _apply_heston_default(self, fit: HestonCalibration) -> None:
        """Put Monte Carlo with the fitted Heston and default in the form."""
        spec = replace(
            self._model_spec(),
            model=Model.MONTE_CARLO,
            eta=1.0,
            recovery=fit.recovery,
            alpha=0.0,
            recovery_basis=RecoveryBasis.FACE,
        )
        self._apply_model(spec)
        self._set("credit_spread", round(fit.implied_spread, 6), percent=True)
        self.heston_fit = fit
        self._show_rows("Joint calibration (Heston + default)", heston_default_rows(fit))

    def _show_rows(self, title: str, rows: list[tuple[str, str]]) -> None:
        self.results.delete(*self.results.get_children())
        parent = self.results.insert("", 0, text=title, open=True, tags=("section",))
        for label, val in rows:
            self.results.insert(parent, "end", text=label, values=(val,))

    def _apply_joint(self, fit: JointFit) -> None:
        """Put the fitted hedge model in the form and show the fit."""
        a = fit.anchored
        spec = replace(
            self._model_spec(),
            model=Model.HAZARD_PDE,
            eta=1.0,
            recovery=a.recovery,
            alpha=a.params.alpha,
            recovery_basis=RecoveryBasis.FACE,
        )
        self._apply_model(spec)
        self._set("volatility", a.params.sigma, percent=True)
        self._set("credit_spread", round(a.implied_spread, 6), percent=True)
        self._show_rows("Joint calibration (hedge model)", joint_rows(fit))

    def _handle(self, kind: str, payload: Any) -> None:
        if kind == "joint":
            if isinstance(payload, HestonCalibration):
                self._apply_heston_default(payload)
                self._set_busy(False, "Heston and the default fitted together. Press Price.")
            else:
                self._apply_joint(payload)
                self._set_busy(
                    False, "Hedge model fitted to the smile and the spread. Press Price."
                )
            return
        if kind == "credit":
            self._show_credit_delta(payload)
            self._set_busy(False, "Delta split with the hedge model of the form (note 19).")
            return
        if kind == "snapshot":
            snap, path = payload
            self._refresh_snapshots(select=path)
            self._set_busy(False, f"Market data of {snap.as_of} saved in {path.name}.")
            return
        if kind == "compared":
            self._show_comparison(payload)
            self._set_busy(False, "Priced and compared with the market. Press Greeks.")
            return
        super()._handle(kind, payload)
        if kind == "priced" and self.market_price is not None:
            v, target = payload, self.market_price
            self._set_busy(True, "Solving implied volatility and credit spread…")
            self._run("compared", lambda: compare(v.bond, v.market, v.spec, target))

    def _hedge_purchase_price(self) -> float | None:
        """Return the typed market price (clean) plus accrued, so the edge shows in the P&L."""
        if self.market_price is None or self.valuation is None:
            return None
        return self.market_price + self.valuation.result.accrued_interest

    def _show_comparison(self, c: Comparison) -> None:
        assert self.valuation is not None
        parent = self.results.insert("", 0, text="Market comparison", open=True, tags=("section",))
        for label, val in c.rows(self.valuation.market):
            self.results.insert(parent, "end", text=label, values=(val,))


def main() -> None:
    """Launch the library pricer."""
    root = tk.Tk()
    ArbApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()


__all__ = ["ArbApp", "main"]
