"""Smoke test of the Tk window (skipped without a display)."""

import gc
import time

import pytest

tk = pytest.importorskip("tkinter")
pytest.importorskip("matplotlib")

from cbresearch.gui.app import PricerApp  # noqa: E402


@pytest.fixture
def app():  # type: ignore[no-untyped-def]
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    yield PricerApp(root)
    root.destroy()
    # free the Tk objects now, on the main thread: a garbage collection that runs
    # later in a worker thread would delete them there (an unraisable error)
    gc.collect()


def pump(app: PricerApp, timeout: float = 60.0) -> None:
    """Process events until the worker thread has finished."""
    t0 = time.time()
    app.root.update()
    while app.busy and time.time() - t0 < timeout:
        app.root.update()
        time.sleep(0.02)
    app.root.update()


def test_price_then_greeks(app: PricerApp) -> None:
    app.vars["n_space"].set("200")
    app.vars["n_time"].set("100")
    assert str(app.greeks_btn["state"]) == "disabled"
    assert app.vars["constraints"].get() == "implicit"
    assert app.vars["call_treatment"].get() == "equity"
    app._on_price()
    pump(app)
    assert app.valuation is not None
    assert str(app.greeks_btn["state"]) == "normal"
    labels = {
        app.results.item(child, "text")
        for section in app.results.get_children()
        for child in app.results.get_children(section)
    }
    assert {"Bond floor B", "TF cash component C", "Parity κS"} <= labels
    app.flags["profiles"].set(False)
    app._on_greeks()
    pump(app)
    names = [app.summary.item(i, "values")[0] for i in app.summary.get_children()]
    assert names[:7] == [
        "Delta",
        "Delta % (Δ/κ, hedge ratio)",
        "Gamma",
        "Vega",
        "Theta",
        "Rho",
        "Credit Rho",
    ]
    assert "of the conversion shares" in app.greek_tabs["delta"][0].cget("text")
    assert len(app.tabs.tabs()) == 8  # Summary, 6 Greeks, Hedging


def test_hedging_tab(app: PricerApp) -> None:
    app.vars["n_space"].set("200")
    app.vars["n_time"].set("100")
    assert str(app.hedge_btn["state"]) == "disabled"
    app._on_price()
    pump(app)
    assert app.valuation is not None
    assert app.vars["hedge_vol"].get() == f"{app.valuation.market.volatility * 100:g}"
    assert str(app.hedge_btn["state"]) == "normal"
    app.vars["hedge_paths"].set("200")
    app._on_hedge()
    pump(app)
    sections = [app.hedge_tree.item(i, "text") for i in app.hedge_tree.get_children()]
    assert "Attribution (mean per path)" in sections
    assert "break-even vol" in app.hedge_info.cget("text")
    assert app.hedge_win is not None
    app.hedge_win.destroy()  # closed by the user: the next simulation opens it again
    app._on_hedge()
    pump(app)
    assert app.hedge_win is not None
    assert app.hedge_win.winfo_exists()
    assert app.tabs.index("current") == len(app.tabs.tabs()) - 1


def test_preset_and_invalid_input(app: PricerApp, monkeypatch: pytest.MonkeyPatch) -> None:
    app._load_preset("AFV (2003) benchmark")
    assert app.vars["coupon_rate"].get() == "8"
    assert app.flags["has_put"].get()
    errors: list[str] = []
    monkeypatch.setattr(
        "cbresearch.gui.app.messagebox.showerror", lambda *a, **k: errors.append(a[1])
    )
    app.vars["spot"].set("abc")
    app._on_price()
    assert errors
    assert "Spot" in errors[0]


def test_arb_rate_curve_mode() -> None:
    """Library window: the Rates menu puts the snapshot's curve in the market."""
    from cbresearch.gui.arb import ArbApp
    from cbresearch.gui.library_service import RATE_MODES

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("no display")
    root.withdraw()
    try:
        arb = ArbApp(root)
        if arb.snapshot is None:
            pytest.skip("no saved snapshot for the first bond")
        _, flat, _ = arb._build()
        assert flat.rate_curve is None
        arb.vars["rate_mode"].set(next(k for k, v in RATE_MODES.items() if v == "curve"))
        bond, market, _ = arb._build()
        assert market.rate_curve is not None
        assert market.rate_curve.zero_rate(bond.maturity) == pytest.approx(flat.rate)
        # local volatility mode, when the snapshot has a calibrated surface
        from cbresearch.gui.library_service import VOL_CHOICES, uses_local_vol

        label = next(k for k, v in VOL_CHOICES.items() if v == "local")
        arb.vars["vol_choice"].set(label)
        if uses_local_vol(arb.snapshot, label):
            _, local, _ = arb._build()
            assert local.local_vol is not None
        # Heston mode: the calibrated parameters go into the market (Monte Carlo)
        from cbresearch.gui.service import Model

        heston = next(k for k, v in VOL_CHOICES.items() if v == "heston")
        arb.vars["vol_choice"].set(heston)
        if uses_local_vol(arb.snapshot, label):  # same condition: a calibrated surface
            _, hes, _ = arb._build()
            assert hes.heston is not None
            assert hes.local_vol is None
            # the joint button, in Heston mode, fits Heston and the default together
            from cbresearch.gui.library_service import heston_default_calibration

            fit_hd = heston_default_calibration(arb.snapshot, 0.4, arb.snapshot.credit_spread)
            arb._apply_heston_default(fit_hd)
            assert arb._model_spec().model is Model.MONTE_CARLO
            _, joint_market, _ = arb._build()
            assert joint_market.heston is not None
            assert joint_market.heston.rho == pytest.approx(fit_hd.params.rho)
        arb.vars["vol_choice"].set(label)
        # the joint fit puts the hedge model in the form
        from cbresearch.gui.library_service import calibrate, joint_calibration
        from cbresearch.gui.service import Model

        if calibrate(arb.snapshot).surface is not None and arb.terms is not None:
            fit = joint_calibration(arb.snapshot, arb.terms, 0.4, arb.snapshot.credit_spread)
            arb._apply_joint(fit)
            spec = arb._model_spec()
            assert spec.model is Model.HAZARD_PDE
            assert spec.eta == 1.0
            assert spec.alpha == pytest.approx(fit.anchored.params.alpha, abs=1e-4)
        # the credit Delta needs a priced bond, then adds its section on top
        assert str(arb.credit_btn["state"]) == "disabled"
        arb.vars["vol_choice"].set(next(iter(VOL_CHOICES)))
        arb.vars["model"].set(Model.HAZARD_PDE.value)
        arb._on_model_change()
        arb.vars["n_space"].set("200")
        arb.vars["n_time"].set("100")
        arb._on_price()
        pump(arb)
        assert arb.valuation is not None
        assert str(arb.credit_btn["state"]) == "normal"
        arb._on_credit_delta()
        pump(arb)
        top = arb.results.get_children()[0]
        assert arb.results.item(top, "text") == "Credit Delta (α model)"
        labels = {arb.results.item(c, "text") for c in arb.results.get_children(top)}
        assert "Credit part from α (sliding put)" in labels
    finally:
        root.destroy()
        gc.collect()  # on the main thread, as in the fixture
