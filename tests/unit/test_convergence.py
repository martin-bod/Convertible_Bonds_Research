import pytest

from cbresearch.analytics import richardson, run_convergence
from cbresearch.core import ValidationError


def test_second_order_sequence_with_reference() -> None:
    study = run_convergence(lambda n: 1.0 + 3.0 / n**2, [10, 20, 40, 80], reference=1.0)
    assert study.last_order == pytest.approx(2.0)
    assert study.extrapolated() == pytest.approx(1.0)
    assert study.rows[0].order is None
    assert study.refinement == pytest.approx(2.0)


def test_first_order_sequence_without_reference() -> None:
    study = run_convergence(lambda n: 5.0 - 2.0 / n, [100, 200, 400, 800])
    assert study.rows[1].order is None
    assert study.last_order == pytest.approx(1.0)
    assert study.extrapolated() == pytest.approx(5.0)
    assert study.extrapolated(order=1.0) == pytest.approx(5.0)


def test_markdown_table() -> None:
    md = run_convergence(lambda n: 1.0 / n, [10, 20, 40], reference=0.0, label="x").to_markdown()
    assert md.splitlines()[0].startswith("| N | value")
    assert "error" in md
    assert len(md.splitlines()) == 5


def test_richardson() -> None:
    assert richardson(1.5, 1.25, 1.0) == pytest.approx(1.0)
    assert richardson(1.04, 1.01, 2.0) == pytest.approx(1.0)


def test_invalid_inputs() -> None:
    with pytest.raises(ValidationError):
        run_convergence(lambda n: 1.0, [10])
    with pytest.raises(ValidationError):
        run_convergence(lambda n: 1.0, [10, 20, 50])
    with pytest.raises(ValidationError):
        run_convergence(lambda n: 1.0, [10, 20]).extrapolated()
