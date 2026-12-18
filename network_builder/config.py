from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class PipelineConfig:
    python: str = ".venv/bin/python"
    data_raw_dir: str = "data-raw"
    data_dir: str = "data"
    model: str = "models/model_LightGBM.pkl"
    selection_mode: str = "probabilistic"
    nace_exclusions: str = ""
    random_state: int = 42
    max_candidates_per_user: int = 30
    max_expected_suppliers: int = 25
    max_suppliers_per_user: int = 25
    max_users_per_supplier: int = 500

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineConfig:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Pipeline config not found: {path}")
        with path.open("r", encoding="utf-8") as handle:
            values = yaml.safe_load(handle) or {}
        unknown = sorted(set(values) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"Unknown pipeline config keys: {unknown}")
        return cls(**values)

    def with_overrides(self, overrides: dict[str, Any]) -> PipelineConfig:
        values = {key: value for key, value in overrides.items() if value is not None}
        return replace(self, **values)

    def validate(self) -> None:
        if self.selection_mode not in {"probabilistic", "topk"}:
            raise ValueError("selection_mode must be one of {'probabilistic', 'topk'}")
        integer_limits = {
            "random_state": self.random_state,
            "max_candidates_per_user": self.max_candidates_per_user,
            "max_expected_suppliers": self.max_expected_suppliers,
            "max_suppliers_per_user": self.max_suppliers_per_user,
            "max_users_per_supplier": self.max_users_per_supplier,
        }
        for name, value in integer_limits.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
