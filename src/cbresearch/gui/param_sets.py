"""Named parameter sets of a library bond, saved in ``library/params/<id>.json``.

A parameter set keeps everything the user chose to price one bond: valuation
date, market inputs (including the hand-set ones such as the borrow cost),
optional market price, model and its settings (hedge-model η, R, α), the
snapshot it started from and a free note. Sets are plain JSON, so they can be
edited by hand and versioned with Git.

File layout::

    {"bond_id": "AMZN_0.75_2030",
     "sets": {"base case": {...}, "stressed credit": {...}}}
"""

import json
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Any

from cbresearch.core.exceptions import ValidationError
from cbresearch.gui.service import MarketInputs, Model, ModelSpec
from cbresearch.instruments.library import LIBRARY, TermSheet
from cbresearch.pricing.credit import RecoveryBasis
from cbresearch.pricing.policy import CallTreatment
from cbresearch.pricing.trees import Discounting
from cbresearch.pricing.tsiveriotis_fernandes import ConstraintMethod

PARAMS = LIBRARY / "params"
"""Folder of the parameter-set files."""

_ENUMS = {
    "model": Model,
    "discounting": Discounting,
    "call_treatment": CallTreatment,
    "constraints": ConstraintMethod,
    "recovery_basis": RecoveryBasis,
}


@dataclass(frozen=True, slots=True)
class ParamSet:
    """Everything needed to reprice a library bond the way the user set it up."""

    name: str
    valuation_date: str
    market: MarketInputs
    model: ModelSpec
    market_price: float | None = None
    conversion_mode: str = ""
    vol_choice: str = ""
    dividend_mode: str = ""
    rate_mode: str = ""
    snapshot: str | None = None
    note: str = ""
    updated: str = ""

    def to_json(self) -> dict[str, Any]:
        """JSON-ready dictionary (enums as their values)."""
        out = asdict(self)
        out["model"] = {k: getattr(v, "value", v) for k, v in out["model"].items()}
        out.pop("name")
        return out

    @classmethod
    def from_json(cls, name: str, raw: dict[str, Any]) -> "ParamSet":
        """Rebuild a set; missing keys take their defaults (older files keep loading)."""
        market_keys = {f.name for f in fields(MarketInputs)}
        market = MarketInputs(**{k: v for k, v in raw["market"].items() if k in market_keys})
        model_raw: dict[str, Any] = {}
        spec_keys = {f.name for f in fields(ModelSpec)}
        for key, val in raw.get("model", {}).items():
            if key in spec_keys:
                model_raw[key] = _ENUMS[key](val) if key in _ENUMS else val
        return cls(
            name=name,
            valuation_date=raw["valuation_date"],
            market=market,
            model=ModelSpec(**model_raw),
            market_price=raw.get("market_price"),
            conversion_mode=raw.get("conversion_mode", ""),
            vol_choice=raw.get("vol_choice", ""),
            dividend_mode=raw.get("dividend_mode", ""),
            rate_mode=raw.get("rate_mode", ""),
            snapshot=raw.get("snapshot"),
            note=raw.get("note", ""),
            updated=raw.get("updated", ""),
        )


def default_model(terms: TermSheet) -> ModelSpec:
    """Return the starting model of a library bond: TF PDE, η = 1, R by seniority, desk α.

    η = 1 (the share jumps to zero on default) is the usual desk assumption and
    R is the market-convention recovery of the notes' seniority. α is the term
    sheet's desk value (``credit_model.alpha``), 0 without one.
    """
    alpha = terms.desk_alpha
    return ModelSpec(eta=1.0, recovery=terms.default_recovery, alpha=alpha or 0.0)


def _path(bond_id: str, folder: Path) -> Path:
    return folder / f"{bond_id}.json"


def _read(bond_id: str, folder: Path) -> dict[str, Any]:
    path = _path(bond_id, folder)
    if not path.exists():
        return {"bond_id": bond_id, "sets": {}}
    raw: dict[str, Any] = json.loads(path.read_text())
    return raw


def list_param_sets(bond_id: str, folder: Path = PARAMS) -> list[str]:
    """Return the names of the saved sets of a bond, in file order."""
    return list(_read(bond_id, folder)["sets"])


def load_param_set(bond_id: str, name: str, folder: Path = PARAMS) -> ParamSet:
    """Read one saved set."""
    sets = _read(bond_id, folder)["sets"]
    if name not in sets:
        raise ValidationError(f"no parameter set {name!r} for {bond_id}")
    return ParamSet.from_json(name, sets[name])


def save_param_set(bond_id: str, params: ParamSet, folder: Path = PARAMS) -> Path:
    """Create or overwrite the set ``params.name`` (stamped with the current time)."""
    name = params.name.strip()
    if not name:
        raise ValidationError("a parameter set needs a name")
    data = _read(bond_id, folder)
    stamped = ParamSet.from_json(name, params.to_json())
    record = stamped.to_json()
    record["updated"] = datetime.now().isoformat(timespec="seconds")
    data["sets"][name] = record
    folder.mkdir(parents=True, exist_ok=True)
    path = _path(bond_id, folder)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return path


def delete_param_set(bond_id: str, name: str, folder: Path = PARAMS) -> None:
    """Remove a saved set (the file is kept, possibly with no set left)."""
    data = _read(bond_id, folder)
    if data["sets"].pop(name, None) is None:
        raise ValidationError(f"no parameter set {name!r} for {bond_id}")
    _path(bond_id, folder).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


__all__ = [
    "PARAMS",
    "ParamSet",
    "default_model",
    "delete_param_set",
    "list_param_sets",
    "load_param_set",
    "save_param_set",
]
