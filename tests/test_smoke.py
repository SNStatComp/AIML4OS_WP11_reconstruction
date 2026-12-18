import joblib
import pandas as pd
from lightgbm import LGBMClassifier

from main import run_pipeline


def test_pipeline_smoke_with_fixture_model(tmp_path):
    enterprises = pd.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "NACE": ["NACE_1", "NACE_1", "NACE_2", "NACE_2"],
            "NUTS3": ["NUTS3_1", "NUTS3_1", "NUTS3_2", "NUTS3_2"],
            "TO": [100.0, 200.0, 300.0, 400.0],
            "WAGES": [20.0, 40.0, 60.0, 80.0],
        }
    )
    pairs = pd.DataFrame(
        {
            "id_user": [1, 1, 2, 2, 3, 3, 4, 4],
            "id_suplier": [2, 3, 1, 4, 1, 4, 1, 3],
            "TO_DIFF": [-100.0, -200.0, 100.0, -200.0, 200.0, -100.0, 300.0, 100.0],
            "WAGES_DIFF": [-20.0, -40.0, 20.0, -40.0, 40.0, -20.0, 60.0, 20.0],
            "NACE_same": [True, False, True, False, False, True, False, True],
            "NUTS3_same": [True, False, True, False, False, True, False, True],
        }
    )
    data_raw = tmp_path / "data-raw"
    data_raw.mkdir()
    enterprises.to_parquet(data_raw / "data.parquet", index=False)
    pairs.to_parquet(data_raw / "pairs.parquet", index=False)

    feature_names = ["diff_TO", "diff_NPE", "same_sector", "same_region", "diff_WAGES"]
    model = LGBMClassifier(n_estimators=2, verbosity=-1)
    model.fit(
        pd.DataFrame(
            [
                [100.0, 0.0, 1.0, 1.0, 20.0],
                [-100.0, 0.0, 0.0, 0.0, -20.0],
                [50.0, 0.0, 1.0, 0.0, 10.0],
                [-50.0, 0.0, 0.0, 1.0, -10.0],
            ],
            columns=feature_names,
        ),
        [1, 0, 1, 0],
    )
    model_path = tmp_path / "model.pkl"
    joblib.dump(model, model_path)

    summary = run_pipeline(
        data_raw_dir=data_raw,
        data_dir=tmp_path / "data",
        model_path=model_path,
        selection_mode="topk",
        random_state=42,
    )

    assert summary["num_edges"] >= 0
    assert (tmp_path / "data" / "reconstructed_network.parquet").exists()
    assert (tmp_path / "data" / "evaluation_summary.json").exists()
