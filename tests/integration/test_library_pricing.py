"""Every bond of the library prices with its saved snapshot, TF and hedge model."""

from datetime import date

import pytest

from cbresearch.gui.library_service import market_inputs, saved_snapshots
from cbresearch.instruments.library import available_terms, load_terms
from cbresearch.market.yahoo import MarketSnapshot
from cbresearch.pricing.credit import HazardModel, HazardPDEPricer
from cbresearch.pricing.tsiveriotis_fernandes import TFPDEPricer


@pytest.mark.parametrize("bond_id", available_terms())
def test_library_bond_prices(bond_id: str) -> None:
    terms = load_terms(bond_id)
    snaps = saved_snapshots(bond_id)
    if not snaps:
        pytest.skip("no saved snapshot")
    snap = MarketSnapshot.load(snaps[-1])  # oldest = the frozen one in the repository
    market = market_inputs(snap, terms, "conversion").to_market()
    bond = terms.to_bond(date.fromisoformat(snap.as_of))
    # 1600 x 1000 made the penalty iteration cycle with period > 2 on MSTR_0_2030
    tf = TFPDEPricer(1600, 1000).price(bond, market).price
    hedge = HazardPDEPricer(800, 500, model=HazardModel(eta=1.0, recovery=0.4))
    hz = hedge.price(bond, market).price
    floor_ish = 0.5 * bond.face
    assert floor_ish < tf < 2.0 * bond.face
    assert hz == pytest.approx(tf, rel=0.06)
    assert tf >= bond.parity(market.spot) - 1e-9
