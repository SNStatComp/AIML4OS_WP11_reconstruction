from network_builder.config import PipelineConfig


def test_config_loads_and_accepts_cli_overrides(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
selection_mode: topk
random_state: 7
max_suppliers_per_user: 12
""",
        encoding="utf-8",
    )

    config = PipelineConfig.from_yaml(config_path).with_overrides(
        {"random_state": 99, "selection_mode": "probabilistic"}
    )
    config.validate()

    assert config.random_state == 99
    assert config.selection_mode == "probabilistic"
    assert config.max_suppliers_per_user == 12


def test_config_rejects_unknown_keys(tmp_path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text("unknown_key: true\n", encoding="utf-8")

    try:
        PipelineConfig.from_yaml(config_path)
    except ValueError as error:
        assert "Unknown pipeline config keys" in str(error)
    else:
        raise AssertionError("Unknown config key was accepted")
