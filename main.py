from __future__ import annotations

import argparse
import json
from pathlib import Path

from network_builder._01_generate_candidates import run_step as run_generate_candidates
from network_builder._02_predict_raw_probs import run_step as run_predict_raw_probs
from network_builder._03_expected_suppliers_per_user import (
    run_step as run_expected_suppliers,
)
from network_builder._04_calibrate_probs import run_step as run_calibrate_probs
from network_builder._05_reconstruct import reconstruct
from network_builder._06_evaluate import run_step as run_evaluate
from network_builder.config import PipelineConfig


def run_pipeline(
    data_raw_dir: str | Path = "data-raw",
    data_dir: str | Path = "data",
    model_path: str | Path = "models/model_LightGBM.pkl",
    selection_mode: str = "probabilistic",
    nace_exclusions_path: str | Path | None = None,
    random_state: int = 42,
    max_candidates_per_user: int = 30,
    max_expected_suppliers: int = 25,
    max_suppliers_per_user: int = 25,
    max_users_per_supplier: int = 500,
) -> dict:
    data_raw_dir = Path(data_raw_dir)
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    candidates_path = data_dir / "candidates.parquet"
    raw_probs_path = data_dir / "raw_probabilities.parquet"
    expected_path = data_dir / "expected_suppliers.parquet"
    calibrated_path = data_dir / "calibrated_probabilities.parquet"
    sampled_path = data_dir / "sampled_edges.parquet"
    reconstructed_path = data_dir / "reconstructed_network.parquet"
    eval_json_path = data_dir / "evaluation_summary.json"
    eval_user_fit_path = data_dir / "evaluation_user_degree_fit.parquet"

    run_generate_candidates(
        data_raw_dir=data_raw_dir,
        output_path=candidates_path,
        max_candidates_per_user=max_candidates_per_user,
        random_state=random_state,
    )
    run_predict_raw_probs(
        candidates_path=candidates_path,
        output_path=raw_probs_path,
        model_path=model_path,
    )
    run_expected_suppliers(
        enterprises_path=data_raw_dir / "data.parquet",
        output_path=expected_path,
        max_expected_suppliers=max_expected_suppliers,
    )
    run_calibrate_probs(
        raw_probabilities_path=raw_probs_path,
        expected_path=expected_path,
        output_path=calibrated_path,
    )
    reconstruct(
        calibrated_path=calibrated_path,
        expected_path=expected_path,
        sampled_path=sampled_path,
        output_path=reconstructed_path,
        enterprises_path=data_raw_dir / "data.parquet",
        nace_exclusions_path=nace_exclusions_path,
        selection_mode=selection_mode,
        random_state=random_state,
        max_suppliers_per_user=max_suppliers_per_user,
        max_users_per_supplier=max_users_per_supplier,
    )
    summary = run_evaluate(
        reconstructed_path=reconstructed_path,
        expected_path=expected_path,
        output_json_path=eval_json_path,
        output_user_fit_path=eval_user_fit_path,
    )

    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run network reconstruction pipeline end-to-end."
    )
    parser.add_argument(
        "--config", default="config.yaml", help="Shared YAML pipeline configuration"
    )
    parser.add_argument("--data-raw-dir")
    parser.add_argument("--data-dir")
    parser.add_argument("--model")
    parser.add_argument("--selection-mode", choices=["probabilistic", "topk"])
    parser.add_argument("--nace-exclusions")
    parser.add_argument("--random-state", type=int)
    parser.add_argument("--max-candidates-per-user", type=int)
    parser.add_argument("--max-expected-suppliers", type=int)
    parser.add_argument("--max-suppliers-per-user", type=int)
    parser.add_argument("--max-users-per-supplier", type=int)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = PipelineConfig.from_yaml(args.config)
    overrides = {
        "data_raw_dir": args.data_raw_dir,
        "data_dir": args.data_dir,
        "model": args.model,
        "selection_mode": args.selection_mode,
        "nace_exclusions": args.nace_exclusions,
        "random_state": args.random_state,
        "max_candidates_per_user": args.max_candidates_per_user,
        "max_expected_suppliers": args.max_expected_suppliers,
        "max_suppliers_per_user": args.max_suppliers_per_user,
        "max_users_per_supplier": args.max_users_per_supplier,
    }
    config = config.with_overrides(overrides)
    config.validate()

    summary = run_pipeline(
        data_raw_dir=config.data_raw_dir,
        data_dir=config.data_dir,
        model_path=config.model,
        selection_mode=config.selection_mode,
        nace_exclusions_path=config.nace_exclusions or None,
        random_state=config.random_state,
        max_candidates_per_user=config.max_candidates_per_user,
        max_expected_suppliers=config.max_expected_suppliers,
        max_suppliers_per_user=config.max_suppliers_per_user,
        max_users_per_supplier=config.max_users_per_supplier,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
