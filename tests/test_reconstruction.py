import numpy as np
import pandas as pd

from network_builder._04_calibrate_probs import calibrate_probabilities
from network_builder._05a_sample_edges import sample_edges
from network_builder._05b_prune_links import prune_links
from network_builder.io import pandas_to_table


def test_calibration_and_topk_selection():
    probabilities = pandas_to_table(
        pd.DataFrame(
            {
                "user_id": [1, 1, 2, 2],
                "supplier_id": [10, 11, 20, 21],
                "raw_probability": [0.8, 0.2, 0.6, 0.4],
            }
        )
    )
    expected = pandas_to_table(
        pd.DataFrame(
            {
                "user_id": [1, 2],
                "expected_num_suppliers": [1, 2],
            }
        )
    )

    calibrated = calibrate_probabilities(probabilities, expected)
    sampled = sample_edges(calibrated, expected, selection_mode="topk", random_state=5)
    sampled_df = sampled.execute()

    assert set(sampled_df["supplier_id"]) == {10, 20, 21}
    assert sampled_df.groupby("user_id").size().to_dict() == {1: 1, 2: 2}


def test_pruning_enforces_degree_limits_and_removes_self_links():
    sampled = pandas_to_table(
        pd.DataFrame(
            {
                "user_id": [1, 1, 1, 2],
                "supplier_id": [10, 11, 1, 10],
                "selection_probability": [0.9, 0.8, 0.7, 0.6],
            }
        )
    )

    pruned = prune_links(
        sampled,
        max_suppliers_per_user=1,
        max_users_per_supplier=1,
    ).execute()

    assert len(pruned) == 1
    assert pruned.iloc[0]["user_id"] == 1
    assert pruned.iloc[0]["supplier_id"] == 10


def test_probabilistic_sampling_is_seeded():
    probabilities = pandas_to_table(
        pd.DataFrame(
            {
                "user_id": np.repeat(1, 5),
                "supplier_id": [10, 11, 12, 13, 14],
                "calibrated_probability": [0.1, 0.2, 0.3, 0.2, 0.2],
            }
        )
    )
    expected = pandas_to_table(
        pd.DataFrame({"user_id": [1], "expected_num_suppliers": [3]})
    )

    first = sample_edges(probabilities, expected, "probabilistic", 42).execute()
    second = sample_edges(probabilities, expected, "probabilistic", 42).execute()

    assert first.equals(second)
