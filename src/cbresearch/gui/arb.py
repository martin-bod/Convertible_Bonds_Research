"""*CB Pricer Arb*: price the real convertibles of ``library/`` against the market.

Same model choice, result panel and Greeks as :mod:`cbresearch.gui.app`, but the
contract comes from a term sheet picked in a drop-down list and the market from
a saved or freshly downloaded snapshot (Yahoo Finance + FRED). An optional
market price gives the richness, the implied volatility and the implied credit
spread.

Run with ``python -m cbresearch.gui.arb``.
"""

import tkinter as tk
from datetime import date
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

from cbresearch.gui.app import INK_2, MARKET_FIELDS, Field, InputError, PricerApp
from cbresearch.gui.library_service import (
    CONVERSION_MODES,
    VOL_CHOICES,
    Comparison,
    bond_at,
    bond_choices,
    compare,
    download_snapshot,
    market_inputs,
    saved_snapshots,
    snapshot_rows,
    term_rows,
)
from cbresearch.gui.service import MarketInputs, ModelSpec
from cbresearch.instruments import ConvertibleBond
from cbresearch.instruments.library import TermSheet, load_terms
from cbresearch.market import MarketData
from cbresearch.market.yahoo import MarketSnapshot

MARKET_PRICE = Field("market_price", "Market price (clean)", "per 100, optional")
NO_SNAPSHOT = "(none — enter the market by hand)"


class ArbApp(PricerApp):
    """Main window of the library pricer."""

    def __init__(self, root: tk.Tk) -> None:
        self.bonds = bond_choices()
        self.terms: TermSheet | None = None
        self.snapshot: MarketSnapshot | None = None
        self.snapshot_files: dict[str, Path] = {}
        self.market_price: float | None = None
        super().__init__(root)
        root.title("cbresearch — CB Pricer Arb (library of real convertibles)")
        self.status.set("Pick a convertible, check the market data and press Price.")

    # ------------------------------------------------------------------ building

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

        data = ttk.LabelFrame(top, text="Market data source", padding=8)
        data.grid(row=0, column=1, sticky="nsew", padx=6)
        data.columnconfigure(1, weight=1)
        data.rowconfigure(4, weight=1)
        self.snap_box = self._combo(data, 0, "snapshot", "Snapshot", [NO_SNAPSHOT])
        self.snap_box.bind("<<ComboboxSelected>>", lambda _e: self._on_snapshot_change())
        vol = self._combo(data, 1, "vol_choice", "Volatility", list(VOL_CHOICES))
        vol.bind("<<ComboboxSelected>>", lambda _e: self._fill_market())
        self.download_btn = ttk.Button(
            data, text="Download today (Yahoo + FRED)", command=self._on_download
        )
        self.download_btn.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        ttk.Label(data, text="Saved in data/market for later use.", foreground=INK_2).grid(
            row=3, column=0, columnspan=3, sticky="w"
        )
        self.snap_tree = self._info_tree(data, 4, 7)

        market = ttk.LabelFrame(top, text="Market (filled from the snapshot)", padding=8)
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
        self._fill_rows(self.terms_tree, term_rows(self.terms))
        self._refresh_snapshots()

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
            return
        self.snapshot = MarketSnapshot.load(path)
        self.vars["valuation_date"].set(self.snapshot.as_of)
        self._fill_market()

    def _fill_market(self) -> None:
        if self.snapshot is None or self.terms is None:
            return
        vol = VOL_CHOICES[self.vars["vol_choice"].get()]
        try:
            values = market_inputs(self.snapshot, self.terms, vol)
        except Exception as exc:
            messagebox.showerror("Market data", str(exc), parent=self.root)
            return
        for f in MARKET_FIELDS:
            self._set(f.key, getattr(values, f.key), f.percent)
        self._fill_rows(self.snap_tree, snapshot_rows(self.snapshot, self.terms))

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
        self.market_price = self._read(MARKET_PRICE, optional=True)
        return bond, market, self._model_spec()

    # ------------------------------------------------------------------ actions

    def _set_busy(self, busy: bool, message: str = "") -> None:
        super()._set_busy(busy, message)
        self.download_btn.configure(state="disabled" if busy else "normal")

    def _on_download(self) -> None:
        if self.busy or self.terms is None:
            return
        terms = self.terms
        self._set_busy(True, f"Downloading market data for {terms.ticker}…")
        self._run("snapshot", lambda: download_snapshot(terms))

    def _handle(self, kind: str, payload: Any) -> None:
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
