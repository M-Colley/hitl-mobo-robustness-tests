from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "bo_sensor_error_simulation.py"

spec = importlib.util.spec_from_file_location("bo_sim", MODULE_PATH)
bo_sim = importlib.util.module_from_spec(spec)
sys.modules["bo_sim"] = bo_sim
assert spec.loader is not None
spec.loader.exec_module(bo_sim)


def make_dummy_df(rows: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    data = {
        col: rng.normal(size=rows)
        for col in bo_sim.PARAM_COLUMNS + bo_sim.OBJECTIVE_MAP["composite"]
    }
    data["User_ID"] = rng.integers(1, 3, size=rows)
    data["Group_ID"] = rng.integers(1, 3, size=rows)
    return pd.DataFrame(data)


def test_parse_objective_list_defaults_to_composite_and_multi() -> None:
    objectives = bo_sim.parse_objective_list(None, None, bo_sim.OBJECTIVE_MAP)
    assert objectives == ["composite", "multi_objective"]


def test_parse_oracle_models_default_set() -> None:
    models = bo_sim.parse_oracle_models("extra_trees", "xgboost,lightgbm,catboost,extra_trees")
    assert models == ["xgboost", "lightgbm", "catboost", "extra_trees"]


def test_parse_oracle_models_auto_mode() -> None:
    assert bo_sim.parse_oracle_models("auto", None) == ["auto"]
    with pytest.raises(ValueError, match="cannot be combined"):
        bo_sim.parse_oracle_models("extra_trees", "auto,extra_trees")


def test_filter_acquisitions_for_objective() -> None:
    single_acqs = ["ei", "ucb", "qei"]
    assert bo_sim.filter_acquisitions_for_objective(single_acqs, "composite") == single_acqs

    multi_acqs = ["qehvi", "qnehvi"]
    assert bo_sim.filter_acquisitions_for_objective(multi_acqs, "multi_objective") == multi_acqs


def test_compute_reference_point_multi_objective() -> None:
    df = make_dummy_df()
    ref = bo_sim.compute_reference_point(
        df,
        "multi_objective",
        bo_sim.OBJECTIVE_MAP["multi_objective"],
    )
    assert ref is not None
    assert ref.shape[0] == len(bo_sim.OBJECTIVE_MAP["multi_objective"])


def test_apply_sensor_error_vector_bias() -> None:
    config = bo_sim.SimulationConfig(
        iterations=5,
        jitter_iteration=2,
        jitter_std=0.1,
        single_error=False,
        initial_samples=1,
        candidate_pool=10,
        objective="composite",
        objective_columns=bo_sim.OBJECTIVE_MAP["composite"],
        param_columns=bo_sim.PARAM_COLUMNS,
        seed=1,
        error_model="bias",
        error_bias=0.5,
        error_spike_prob=0.1,
        error_spike_std=0.2,
        dropout_strategy="hold_last",
        normalize_objective=False,
        objective_weights=None,
        acq_num_restarts=2,
        acq_raw_samples=8,
        acq_maxiter=15,
        acq_mc_samples=32,
        ref_point=None,
    )
    rng = np.random.default_rng(0)
    true_value = np.array([1.0, 2.0])
    expected_rng = np.random.default_rng(0)
    jitter = expected_rng.normal(0.0, config.jitter_std, size=true_value.shape)
    expected_bias = np.full_like(true_value, config.error_bias, dtype=float)
    expected_error = expected_bias + jitter
    observed, error = bo_sim.apply_sensor_error(true_value, 3, config, rng, true_value)
    assert np.allclose(observed, true_value + expected_error)
    assert np.allclose(error, expected_error)


def test_oracle_builders_for_key_models() -> None:
    df = make_dummy_df()
    for model_name in ["xgboost", "lightgbm", "extra_trees"]:
        oracle = bo_sim.build_oracle(
            df=df,
            objective="composite",
            objective_columns=bo_sim.OBJECTIVE_MAP["composite"],
            param_columns=bo_sim.PARAM_COLUMNS,
            seed=7,
            normalize=False,
            weights=None,
            oracle_model=model_name,
            oracle_augmentation="none",
            oracle_augment_repeats=0,
            oracle_augment_std=0.0,
            oracle_fast=True,
        )
        pred = oracle.predict(df[bo_sim.PARAM_COLUMNS].iloc[0].to_numpy(dtype=float))
        assert pred.shape == (1,)


def test_oracle_builders_multi_objective_xgboost() -> None:
    df = make_dummy_df()
    oracle = bo_sim.build_oracle(
        df=df,
        objective="multi_objective",
        objective_columns=bo_sim.OBJECTIVE_MAP["multi_objective"],
        param_columns=bo_sim.PARAM_COLUMNS,
        seed=7,
        normalize=False,
        weights=None,
        oracle_model="xgboost",
        oracle_augmentation="none",
        oracle_augment_repeats=0,
        oracle_augment_std=0.0,
        oracle_fast=True,
    )
    pred = oracle.predict(df[bo_sim.PARAM_COLUMNS].iloc[0].to_numpy(dtype=float))
    assert pred.shape == (len(bo_sim.OBJECTIVE_MAP["multi_objective"]),)


def _make_error_config(error_model: str, jitter_std: float = 0.1) -> bo_sim.SimulationConfig:
    return bo_sim.SimulationConfig(
        iterations=5,
        jitter_iteration=2,
        jitter_std=jitter_std,
        single_error=False,
        initial_samples=1,
        candidate_pool=10,
        objective="composite",
        objective_columns=bo_sim.OBJECTIVE_MAP["composite"],
        param_columns=bo_sim.PARAM_COLUMNS,
        seed=1,
        error_model=error_model,
        error_bias=0.5,
        error_spike_prob=1.0,
        error_spike_std=0.2,
        dropout_strategy="hold_last",
        normalize_objective=False,
        objective_weights=None,
        acq_num_restarts=2,
        acq_raw_samples=8,
        acq_maxiter=15,
        acq_mc_samples=32,
        ref_point=None,
    )


def test_apply_sensor_error_uses_jitter_for_gaussian() -> None:
    config = _make_error_config("gaussian")
    true_value = np.array([1.0, 2.0])
    rng = np.random.default_rng(1)
    expected_rng = np.random.default_rng(1)
    jitter = expected_rng.normal(0.0, config.jitter_std, size=true_value.shape)
    observed, error = bo_sim.apply_sensor_error(true_value, 3, config, rng, true_value)
    assert np.allclose(observed, true_value + jitter)
    assert np.allclose(error, jitter)


def test_apply_sensor_error_uses_jitter_for_dropout() -> None:
    config = _make_error_config("dropout")
    true_value = np.array([1.0, 2.0])
    previous_observed = np.array([0.5, 1.5])
    rng = np.random.default_rng(2)
    expected_rng = np.random.default_rng(2)
    jitter = expected_rng.normal(0.0, config.jitter_std, size=true_value.shape)
    expected_observed = previous_observed + jitter
    observed, error = bo_sim.apply_sensor_error(true_value, 3, config, rng, previous_observed)
    assert np.allclose(observed, expected_observed)
    assert np.allclose(error, expected_observed - true_value)


def test_apply_sensor_error_uses_jitter_for_spike() -> None:
    config = _make_error_config("spike")
    true_value = np.array([1.0, 2.0])
    rng = np.random.default_rng(3)
    expected_rng = np.random.default_rng(3)
    jitter = expected_rng.normal(0.0, config.jitter_std, size=true_value.shape)
    _ = expected_rng.random()
    spike = expected_rng.normal(0.0, config.error_spike_std, size=true_value.shape)
    combined = spike + jitter
    observed, error = bo_sim.apply_sensor_error(true_value, 3, config, rng, true_value)
    assert np.allclose(observed, true_value + combined)
    assert np.allclose(error, combined)


def test_apply_sensor_error_drift_ramps_linearly_plus_jitter() -> None:
    config = _make_error_config("drift", jitter_std=1.0)
    # iterations=5, jitter_iteration=2 -> span = 3; at iteration 5 the ramp
    # reaches the full jitter_std. Drift adds the ramp ON TOP of the ordinary
    # gaussian jitter (review fix: the old ramp-only variant made drift the
    # only deterministic, jitter-free error model).
    true_value = np.array([1.0, 2.0])
    rng = np.random.default_rng(0)
    expected_rng = np.random.default_rng(0)
    jitter3 = expected_rng.normal(0.0, config.jitter_std, size=true_value.shape)
    observed3, error3 = bo_sim.apply_sensor_error(true_value, 3, config, rng, true_value)
    assert np.allclose(error3, 1.0 * (3 - 2) / 3 + jitter3)
    jitter5 = expected_rng.normal(0.0, config.jitter_std, size=true_value.shape)
    observed5, error5 = bo_sim.apply_sensor_error(true_value, 5, config, rng, true_value)
    assert np.allclose(error5, 1.0 + jitter5)
    assert np.allclose(observed5, true_value + error5)


def test_apply_sensor_error_ar1_first_step_is_stationary_draw() -> None:
    config = _make_error_config("ar1", jitter_std=0.5)
    true_value = np.array([1.0, 2.0])
    rng = np.random.default_rng(5)
    expected_rng = np.random.default_rng(5)
    jitter = expected_rng.normal(0.0, config.jitter_std, size=true_value.shape)
    # iteration == jitter_iteration + 1: the first post-onset error is a full
    # stationary N(0, jitter_std) draw regardless of previous_error
    # (cold-start fix: e_0 = 0 made the first error SD only std*sqrt(1-rho^2)).
    observed, error = bo_sim.apply_sensor_error(
        true_value, 3, config, rng, true_value, previous_error=np.array([0.3, -0.2])
    )
    assert np.allclose(error, jitter)
    assert np.allclose(observed, true_value + jitter)


def test_apply_sensor_error_ar1_is_serially_correlated() -> None:
    config = _make_error_config("ar1", jitter_std=0.5)
    rho = config.error_ar1_rho
    true_value = np.array([1.0, 2.0])
    rng = np.random.default_rng(5)
    expected_rng = np.random.default_rng(5)
    # apply_sensor_error draws the base jitter first, then the AR innovation.
    _ = expected_rng.normal(0.0, config.jitter_std, size=true_value.shape)
    innovation = expected_rng.normal(
        0.0, config.jitter_std * np.sqrt(1.0 - rho**2), size=true_value.shape
    )
    previous_error = np.array([0.3, -0.2])
    # iteration 4 (past the stationary first post-onset step at iteration 3):
    # the AR recursion applies.
    observed, error = bo_sim.apply_sensor_error(
        true_value, 4, config, rng, true_value, previous_error=previous_error
    )
    assert np.allclose(error, rho * previous_error + innovation)
    assert np.allclose(observed, true_value + error)


def test_apply_sensor_error_clips_and_rounds_to_response_scale() -> None:
    import dataclasses

    config = dataclasses.replace(
        _make_error_config("gaussian", jitter_std=100.0),
        response_clip_low=np.array([1.0, 1.0]),
        response_clip_high=np.array([7.0, 7.0]),
        response_round=1.0,
    )
    true_value = np.array([4.0, 4.0])
    for seed in range(10):
        observed, _ = bo_sim.apply_sensor_error(
            true_value, 3, config, np.random.default_rng(seed), true_value
        )
        assert np.all(observed >= 1.0) and np.all(observed <= 7.0)
        assert np.allclose(observed, np.round(observed))


def test_resolve_sweep_values_conflict_and_fallbacks() -> None:
    parse = lambda raw: bo_sim.parse_float_list(raw, 0.2)
    flags = ("--jitter-stds", "--jitter-std")
    # Plural wins when given alone.
    assert bo_sim.resolve_sweep_values("0.1,0.3", None, "1,2", parse, flags) == [0.1, 0.3]
    # Singular is honored (previously silently ignored).
    assert bo_sim.resolve_sweep_values(None, 0.7, "1,2", parse, flags) == [0.7]
    # Default sweep applies when neither flag is set.
    assert bo_sim.resolve_sweep_values(None, None, "1,2", parse, flags) == [1.0, 2.0]
    # Passing both is an explicit error, not silent precedence.
    with pytest.raises(ValueError, match="not both"):
        bo_sim.resolve_sweep_values("0.1", 0.7, "1,2", parse, flags)


def test_parse_error_models_conflict_and_default() -> None:
    assert bo_sim.parse_error_models(None, None) == ["gaussian", "bias"]
    assert bo_sim.parse_error_models("drift", None) == ["drift"]
    with pytest.raises(ValueError, match="not both"):
        bo_sim.parse_error_models("gaussian", "gaussian,bias")


def test_validate_sweeps_allows_onset_zero() -> None:
    bo_sim.validate_sweeps([0, 10], [0.5], iterations=20)  # should not raise
    with pytest.raises(ValueError, match="jitter-iteration"):
        bo_sim.validate_sweeps([-1], [0.5], iterations=20)


def test_filter_acquisitions_includes_model_free_floors() -> None:
    acqs = ["ei", "random", "sobol", "qehvi"]
    assert bo_sim.filter_acquisitions_for_objective(acqs, "composite") == ["ei", "random", "sobol"]
    assert bo_sim.filter_acquisitions_for_objective(acqs, "multi_objective") == [
        "random",
        "sobol",
        "qehvi",
    ]


def test_aggregate_design_means_collapses_repeats() -> None:
    params = bo_sim.PARAM_COLUMNS
    objs = bo_sim.OBJECTIVE_MAP["composite"]
    # Two distinct designs, each rated twice with different objective values.
    data = {col: [0.0, 0.0, 1.0, 1.0] for col in params}
    for obj in objs:
        data[obj] = [2.0, 4.0, 10.0, 20.0]  # design A mean 3, design B mean 15
    df = pd.DataFrame(data)
    agg = bo_sim.aggregate_design_means(df, list(params), list(objs))
    assert len(agg) == 2  # one row per unique design
    a = agg[agg[params[0]] == 0.0]
    b = agg[agg[params[0]] == 1.0]
    for obj in objs:
        assert float(a[obj].iloc[0]) == 3.0
        assert float(b[obj].iloc[0]) == 15.0


def test_dataset_config_oracle_target_default_and_parse(tmp_path: Path) -> None:
    # Default is the original individual-row behavior.
    cfg = bo_sim.DatasetConfig(
        name="x", data_dirs=[tmp_path], param_columns=["a"],
        objective_map={"composite": ["o"]},
    )
    assert cfg.oracle_target == "individual"

    # A local (non-URL) data_dir resolves without cloning, so parsing is safe.
    good = tmp_path / "good.json"
    good.write_text(json.dumps([{
        "name": "ehmi", "data_dir": str(tmp_path), "oracle_target": "mean",
        "param_columns": ["a"], "objective_map": {"composite": ["o"]},
    }]))
    parsed = bo_sim.parse_dataset_configs(None, good, tmp_path / "cache")
    assert parsed[0].oracle_target == "mean"

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{
        "name": "ehmi", "data_dir": str(tmp_path), "oracle_target": "bogus",
        "param_columns": ["a"], "objective_map": {"composite": ["o"]},
    }]))
    with pytest.raises(ValueError, match="oracle_target"):
        bo_sim.parse_dataset_configs(None, bad, tmp_path / "cache")


def test_log_hypervolume_acquisitions_are_multi_objective() -> None:
    # The numerically-stable log variants must be treated as multi-objective
    # acquisitions (and excluded from single-objective runs), exactly like the
    # plain qEHVI/qNEHVI they replace.
    assert "qlogehvi" in bo_sim.MULTI_ACQUISITION_CHOICES
    assert "qlognehvi" in bo_sim.MULTI_ACQUISITION_CHOICES
    acqs = ["qlogehvi", "qlognehvi", "random"]
    assert bo_sim.filter_acquisitions_for_objective(acqs, "multi_objective") == acqs
    assert bo_sim.filter_acquisitions_for_objective(acqs, "composite") == ["random"]


def test_estimate_oracle_optimum_anchored_on_known_points() -> None:
    class PeakOracle:
        def predict_many(self, X: np.ndarray) -> np.ndarray:
            # Sharp spike at the known point that random search will miss.
            target = np.array([0.123456, 0.654321])
            dist = np.linalg.norm(X - target, axis=1)
            return np.where(dist < 1e-9, 100.0, 0.0).reshape(-1, 1)

    bounds = bo_sim.Bounds(low=np.zeros(2), high=np.ones(2))
    X_known = np.array([[0.123456, 0.654321]])
    y_opt = bo_sim.estimate_oracle_optimum(
        PeakOracle(), bounds, seed=0, n=10_000, batch_size=5_000, X_known=X_known
    )
    assert np.isclose(y_opt, 100.0)


def test_parse_float_list_invalid_value_has_clear_error() -> None:
    with pytest.raises(ValueError, match="Invalid float list"):
        bo_sim.parse_float_list("0.1,abc,0.3", default=0.2)


def test_parse_int_list_invalid_value_has_clear_error() -> None:
    with pytest.raises(ValueError, match="Invalid int list"):
        bo_sim.parse_int_list("1,two,3", default=1)


def test_validate_sweeps_rejects_iteration_equal_to_total_iterations() -> None:
    with pytest.raises(ValueError, match=r"within \[0, iterations - 1\]"):
        bo_sim.validate_sweeps([100], [0.1], iterations=100)


def test_compute_objective_handles_zero_range_when_normalizing() -> None:
    df = pd.DataFrame({"s1": [1.0, 1.0, 1.0], "s2": [2.0, 3.0, 4.0]})
    objective = bo_sim.compute_objective(df, ["s1", "s2"], normalize=True, weights=None)
    assert np.allclose(objective.to_numpy(), np.array([0.0, 0.25, 0.5]))


def test_augment_oracle_data_zero_repeats_returns_original_arrays() -> None:
    rng = np.random.default_rng(123)
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([0.1, 0.2])
    X_aug, y_aug = bo_sim.augment_oracle_data(X, y, rng, "jitter", repeats=0, noise_std=0.01)
    assert np.array_equal(X_aug, X)
    assert np.array_equal(y_aug, y)


def test_augment_oracle_data_jitter() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(10, 3))
    y = rng.normal(size=10)
    X_aug, y_aug = bo_sim.augment_oracle_data(X, y, rng, "jitter", repeats=2, noise_std=0.01)
    assert X_aug.shape[0] == 30
    assert y_aug.shape[0] == 30


def test_augment_oracle_data_jitter_respects_bounds() -> None:
    rng = np.random.default_rng(0)
    X = np.array([[0.0, 0.5], [1.0, 0.7]], dtype=float)
    y = np.array([1.0, 2.0], dtype=float)
    X_aug, _ = bo_sim.augment_oracle_data(
        X,
        y,
        rng,
        "jitter",
        repeats=3,
        noise_std=5.0,
        low=np.array([0.0, 0.0], dtype=float),
        high=np.array([1.0, 1.0], dtype=float),
    )
    assert np.all(X_aug >= 0.0)
    assert np.all(X_aug <= 1.0)


def test_infer_oracle_groups_prefers_user_id() -> None:
    df = pd.DataFrame(
        {
            "User_ID": [1, 1, 2, 2],
            bo_sim.OBSERVATION_SOURCE_COLUMN: ["a", "a", "b", "b"],
        }
    )
    groups, source = bo_sim.infer_oracle_groups(df)
    assert source == "User_ID"
    assert groups is not None
    assert set(groups.tolist()) == {"1", "2"}


def test_infer_oracle_groups_falls_back_to_source_file() -> None:
    df = pd.DataFrame(
        {
            bo_sim.OBSERVATION_SOURCE_COLUMN: ["a", "a", "b", "b"],
        }
    )
    groups, source = bo_sim.infer_oracle_groups(df)
    assert source == bo_sim.OBSERVATION_SOURCE_COLUMN
    assert groups is not None
    assert set(groups.tolist()) == {"a", "b"}


def test_load_and_resolve_oracle_selection(tmp_path: Path) -> None:
    selection_path = tmp_path / "best_oracle_models.json"
    selection_path.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "name": "demo",
                        "objectives": {
                            "composite": {
                                "best_model": "xgboost",
                                "scores": {"xgboost": 0.9},
                            }
                        },
                    }
                ]
            }
        )
    )

    selection = bo_sim.load_oracle_selection(selection_path)
    resolved = bo_sim.resolve_oracle_models_for_objective(
        ["auto"],
        "demo",
        "composite",
        selection,
    )

    assert selection[("demo", "composite")]["best_model"] == "xgboost"
    assert resolved == ["xgboost"]


def test_parse_dataset_configs_from_json(tmp_path: Path) -> None:
    config_path = tmp_path / "datasets.json"
    config_path.write_text(
        """
        [
          {
            "name": "dataset_a",
            "data_dir": "data/a",
            "param_columns": ["p1", "p2"],
            "objective_map": {"score": ["s1", "s2"]},
            "observation_glob": "ObservationsPerEvaluation.csv"
          }
        ]
        """
    )
    datasets = bo_sim.parse_dataset_configs(Path("default"), config_path, tmp_path)
    assert len(datasets) == 1
    assert datasets[0].name == "dataset_a"
    assert datasets[0].param_columns == ["p1", "p2"]
    assert datasets[0].objective_map["score"] == ["s1", "s2"]


def test_parse_dataset_configs_resolves_remote_data_dir_without_dataset_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cached_dir = tmp_path / "cached_repo"
    cached_dir.mkdir()
    seen_urls: list[str] = []

    def fake_fetch_remote_dataset(url: str, cache_dir: Path) -> Path:
        seen_urls.append(url)
        assert cache_dir == tmp_path
        return cached_dir

    monkeypatch.setattr(bo_sim, "fetch_remote_dataset", fake_fetch_remote_dataset)

    datasets = bo_sim.parse_dataset_configs(
        "https://github.com/example/demo-data",
        None,
        tmp_path,
    )

    assert seen_urls == ["https://github.com/example/demo-data"]
    assert datasets[0].data_dirs == [cached_dir]


def test_parse_dataset_configs_uses_repo_dataset_config_by_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_data_dir = tmp_path / "legacy_default_data_dir"
    default_data_dir.mkdir()
    local_dataset_dir = tmp_path / "local_dataset"
    local_dataset_dir.mkdir()
    config_path = tmp_path / "datasets.json"
    config_path.write_text(
        json.dumps(
            [
                {
                    "name": "fallback_dataset",
                    "data_dir": str(local_dataset_dir),
                    "param_columns": ["p1", "p2"],
                    "objective_map": {"score": ["s1"]},
                }
            ]
        )
    )

    monkeypatch.setattr(bo_sim, "DATA_DIR", default_data_dir)
    monkeypatch.setattr(bo_sim, "DEFAULT_DATASET_CONFIG_PATH", config_path)

    datasets = bo_sim.parse_dataset_configs(None, None, tmp_path)

    assert len(datasets) == 1
    assert datasets[0].name == "fallback_dataset"
    assert datasets[0].data_dirs == [local_dataset_dir]


def test_parse_dataset_configs_falls_back_to_legacy_default_data_dir_without_repo_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_data_dir = tmp_path / "legacy_default_data_dir"
    default_data_dir.mkdir()
    missing_config_path = tmp_path / "missing_datasets.json"

    monkeypatch.setattr(bo_sim, "DATA_DIR", default_data_dir)
    monkeypatch.setattr(bo_sim, "DEFAULT_DATASET_CONFIG_PATH", missing_config_path)

    datasets = bo_sim.parse_dataset_configs(None, None, tmp_path)

    assert len(datasets) == 1
    assert datasets[0].name == bo_sim.DEFAULT_DATASET_NAME
    assert datasets[0].data_dirs == [default_data_dir]


def test_combine_dataset_configs_intersection() -> None:
    dataset_a = bo_sim.DatasetConfig(
        name="a",
        data_dirs=[Path("a")],
        param_columns=["p1", "p2"],
        objective_map={"score": ["s1"], "alt": ["a1"]},
    )
    dataset_b = bo_sim.DatasetConfig(
        name="b",
        data_dirs=[Path("b")],
        param_columns=["p1", "p2"],
        objective_map={"score": ["s1"], "other": ["o1"]},
    )
    combined = bo_sim.combine_dataset_configs([dataset_a, dataset_b], name="combined")
    assert combined is not None
    assert combined.objective_map == {"score": ["s1"]}


def test_resolve_data_dirs_local(tmp_path: Path) -> None:
    local_dir = tmp_path / "data"
    local_dir.mkdir()
    resolved = bo_sim.resolve_data_dirs([str(local_dir)], tmp_path)
    assert resolved == [local_dir]


def test_is_remote_dataset_path() -> None:
    assert bo_sim.is_remote_dataset_path("https://github.com/M-Colley/opticarvis-data")
    assert bo_sim.is_remote_dataset_path("git@github.com:M-Colley/opticarvis-data.git")
    assert bo_sim.is_remote_dataset_path("https://github.com/M-Colley/opticarvis-data.git")
    assert not bo_sim.is_remote_dataset_path("/tmp/opticarvis-data")


def test_load_observations_multiple_dirs(tmp_path: Path) -> None:
    data_dir_a = tmp_path / "data_a"
    data_dir_b = tmp_path / "data_b"
    data_dir_a.mkdir()
    data_dir_b.mkdir()
    columns = bo_sim.PARAM_COLUMNS + bo_sim.OBJECTIVE_MAP["composite"] + ["User_ID", "Group_ID"]
    df = pd.DataFrame({col: [1.0, 2.0] for col in columns})
    df.to_csv(data_dir_a / "ObservationsPerEvaluation.csv", sep=";", index=False)
    df.to_csv(data_dir_b / "ObservationsPerEvaluation.csv", sep=";", index=False)

    dataset = bo_sim.DatasetConfig(
        name="multi",
        data_dirs=[data_dir_a, data_dir_b],
        param_columns=bo_sim.PARAM_COLUMNS,
        objective_map=bo_sim.OBJECTIVE_MAP,
    )
    loaded = bo_sim.load_observations(dataset, "composite")
    assert loaded.shape[0] == 4


def _make_adjustment_results(iterations: int = 4) -> pd.DataFrame:
    # Quadratic params so the (t+1)->(t+2) delta differs from (t)->(t+1).
    iters = list(range(1, iterations + 1))
    return pd.DataFrame(
        {
            "iteration": iters,
            "p1": [float(i) ** 2 * 0.1 for i in iters],
            "p2": [float(i) ** 2 * 0.2 for i in iters],
            "best_true_so_far": [1.0 + 0.5 * i for i in iters],
            "simple_regret_true": [0.5 - 0.1 * i for i in iters],
            "regret_cum_true": [0.5 * i for i in iters],
            "regret_avg_true": [0.5] * len(iters),
            "inference_simple_regret_true": [0.6 - 0.1 * i for i in iters],
            "acq_opt_failed": [False] * len(iters),
        }
    )


def test_summarize_adjustment_includes_avg_regret() -> None:
    results = _make_adjustment_results(iterations=3)
    summary = bo_sim.summarize_adjustment(results, 1, ["p1", "p2"])
    assert np.isclose(summary["final_avg_regret_true"], 0.5)
    assert np.isclose(summary["final_inference_simple_regret_true"], 0.3)


def test_summarize_adjustment_uses_response_step_convention() -> None:
    """The delta must span (jitter_iteration+1) -> (jitter_iteration+2):
    noise first affects the observation at t+1 and the first candidate that
    can react is proposed at t+2 (README convention)."""
    results = _make_adjustment_results(iterations=4)
    jit = 1
    summary = bo_sim.summarize_adjustment(results, jit, ["p1", "p2"])
    # p1 = 0.1*i^2: delta over iterations 2->3 is 0.1*(9-4) = 0.5
    assert np.isclose(summary["delta_p1"], 0.5)
    assert np.isclose(summary["delta_p2"], 1.0)
    expected_l2 = float(np.linalg.norm([0.5, 1.0]))
    assert np.isclose(summary["delta_l2_norm"], expected_l2)


def test_summarize_adjustment_nan_when_response_step_out_of_range() -> None:
    results = _make_adjustment_results(iterations=3)
    # jit=2 -> response step is iterations 3->4, but the run ends at 3.
    summary = bo_sim.summarize_adjustment(results, 2, ["p1", "p2"])
    assert np.isnan(summary["delta_l2_norm"])
    # Run-level summaries are still reported.
    assert np.isfinite(summary["final_simple_regret_true"])


def test_screen_candidate_pool_returns_ranked_initial_conditions() -> None:
    class IncreasingAcquisition:
        def __call__(self, X: torch.Tensor) -> torch.Tensor:
            return X.sum(dim=-1).squeeze(-1)

    bounds = bo_sim.Bounds(
        low=np.array([0.0, 0.0], dtype=float),
        high=np.array([1.0, 1.0], dtype=float),
    )
    best_candidate, initial_conditions = bo_sim.screen_candidate_pool(
        acqf=IncreasingAcquisition(),
        bounds=bounds,
        rng=np.random.default_rng(0),
        candidate_pool=8,
        num_restarts=3,
    )

    assert initial_conditions.shape == (3, 1, 2)
    scores = initial_conditions.squeeze(1).sum(dim=1).numpy()
    assert np.all(scores[:-1] >= scores[1:])
    assert torch.allclose(best_candidate, initial_conditions[0])


def test_validate_inputs_rejects_non_positive_candidate_pool() -> None:
    args = argparse.Namespace(
        iterations=10,
        initial_samples=2,
        candidate_pool=0,
        error_spike_prob=0.1,
        oracle_opt_samples=10_000,
        oracle_opt_batch_size=1,
        acq_mc_samples=8,
        oracle_augment_repeats=0,
        oracle_augment_std=0.0,
    )
    with pytest.raises(ValueError, match="candidate-pool"):
        bo_sim.validate_inputs(args)


def test_run_simulation_multiobjective_regret_not_double_counted() -> None:
    class SequenceOracle:
        def __init__(self, outputs: list[np.ndarray]) -> None:
            self._outputs = [np.asarray(value, dtype=float) for value in outputs]
            self._index = 0

        def predict(self, x: np.ndarray) -> np.ndarray:
            value = self._outputs[self._index]
            self._index += 1
            return value

    outputs = [
        np.array([1.0, 1.0]),
        np.array([2.0, 0.5]),
        np.array([0.5, 2.0]),
    ]
    ref_point = np.array([0.0, 0.0], dtype=float)
    oracle = SequenceOracle(outputs)
    bounds = bo_sim.Bounds(
        low=np.array([0.0, 0.0], dtype=float),
        high=np.array([1.0, 1.0], dtype=float),
    )
    config = bo_sim.SimulationConfig(
        iterations=3,
        jitter_iteration=1,
        jitter_std=0.0,
        single_error=False,
        initial_samples=3,
        candidate_pool=4,
        objective="multi_objective",
        objective_columns=["o1", "o2"],
        param_columns=["p1", "p2"],
        seed=7,
        error_model="gaussian",
        error_bias=0.0,
        error_spike_prob=0.0,
        error_spike_std=0.0,
        dropout_strategy="hold_last",
        normalize_objective=False,
        objective_weights=None,
        acq_num_restarts=2,
        acq_raw_samples=8,
        acq_maxiter=15,
        acq_mc_samples=16,
        ref_point=ref_point,
    )

    results = bo_sim.run_simulation(
        oracle=oracle,
        bounds=bounds,
        config=config,
        acq=bo_sim.AcquisitionConfig(name="greedy"),
        rng=np.random.default_rng(7),
        jitter_rng=None,
        run_id="demo",
        apply_error=False,
        oracle_model="dummy",
        y_opt=10.0,
    )

    hv_values = []
    running = []
    for output in outputs:
        running.append(output)
        hv_values.append(bo_sim._compute_hypervolume(running, ref_point))
    expected_cumulative = np.cumsum([max(0.0, 10.0 - hv) for hv in hv_values])

    assert np.allclose(results["regret_cum_true"].to_numpy(dtype=float), expected_cumulative)
    assert np.allclose(
        results["regret_avg_true"].to_numpy(dtype=float),
        expected_cumulative / np.arange(1, len(expected_cumulative) + 1, dtype=float),
    )


# ---------------------------------------------------------------------------
# validate_inputs edge cases
# ---------------------------------------------------------------------------

def _make_valid_args(**overrides) -> argparse.Namespace:
    defaults = dict(
        iterations=10,
        initial_samples=2,
        candidate_pool=5,
        error_spike_prob=0.1,
        oracle_opt_samples=10_000,
        oracle_opt_batch_size=1,
        acq_mc_samples=8,
        oracle_augment_repeats=0,
        oracle_augment_std=0.0,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_validate_inputs_rejects_iterations_le_1() -> None:
    with pytest.raises(ValueError, match="iterations"):
        bo_sim.validate_inputs(_make_valid_args(iterations=1))


def test_validate_inputs_rejects_initial_samples_gte_iterations() -> None:
    with pytest.raises(ValueError, match="initial-samples"):
        bo_sim.validate_inputs(_make_valid_args(initial_samples=10, iterations=10))


def test_validate_inputs_rejects_initial_samples_lt_1() -> None:
    with pytest.raises(ValueError, match="initial-samples"):
        bo_sim.validate_inputs(_make_valid_args(initial_samples=0))


def test_validate_inputs_rejects_spike_prob_out_of_range() -> None:
    with pytest.raises(ValueError, match="error-spike-prob"):
        bo_sim.validate_inputs(_make_valid_args(error_spike_prob=1.5))


def test_validate_inputs_rejects_small_oracle_opt_samples() -> None:
    with pytest.raises(ValueError, match="oracle-opt-samples"):
        bo_sim.validate_inputs(_make_valid_args(oracle_opt_samples=999))


def test_validate_inputs_accepts_valid_args() -> None:
    bo_sim.validate_inputs(_make_valid_args())  # should not raise


# ---------------------------------------------------------------------------
# compute_reference_point
# ---------------------------------------------------------------------------

def test_compute_reference_point_returns_none_for_single_objective() -> None:
    df = make_dummy_df()
    ref = bo_sim.compute_reference_point(df, "composite", bo_sim.OBJECTIVE_MAP["composite"])
    assert ref is None


def test_compute_reference_point_shape_matches_objectives() -> None:
    df = make_dummy_df()
    cols = bo_sim.OBJECTIVE_MAP["multi_objective"]
    ref = bo_sim.compute_reference_point(df, "multi_objective", cols)
    assert ref is not None
    assert ref.shape == (len(cols),)
    # reference point must be strictly below the observed min
    min_vals = df[cols].min().to_numpy()
    assert np.all(ref < min_vals)


# ---------------------------------------------------------------------------
# _compute_hypervolume
# ---------------------------------------------------------------------------

def test_compute_hypervolume_single_point() -> None:
    ref = np.array([0.0, 0.0])
    hv = bo_sim._compute_hypervolume([np.array([1.0, 2.0])], ref)
    assert np.isclose(hv, 2.0)


def test_compute_hypervolume_two_dominating_points() -> None:
    ref = np.array([0.0, 0.0])
    # [2,1] and [1,2] together cover more than either alone
    hv = bo_sim._compute_hypervolume([np.array([2.0, 1.0]), np.array([1.0, 2.0])], ref)
    assert hv > 2.0  # strictly more than a single dominant point


def test_compute_hypervolume_dominated_point_ignored() -> None:
    ref = np.array([0.0, 0.0])
    hv_single = bo_sim._compute_hypervolume([np.array([2.0, 2.0])], ref)
    hv_with_dominated = bo_sim._compute_hypervolume(
        [np.array([2.0, 2.0]), np.array([1.0, 1.0])], ref
    )
    assert np.isclose(hv_single, hv_with_dominated)


# ---------------------------------------------------------------------------
# BoTorch acquisition construction regression tests (review finding: the
# qnehvi arm silently ran as the random fallback for months because a
# TypeError in construction was only ever caught by the fallback handler).
# Every acquisition must construct AND yield a candidate on tiny data.
# ---------------------------------------------------------------------------

def _tiny_single_objective_model():
    from botorch.models import SingleTaskGP
    from botorch.models.transforms import Normalize, Standardize

    torch.manual_seed(0)
    train_X = torch.rand(6, 2, dtype=torch.double)
    train_Y = (train_X.sum(dim=1, keepdim=True) + 0.05 * torch.randn(6, 1, dtype=torch.double))
    bounds_tensor = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    gp = SingleTaskGP(
        train_X, train_Y,
        input_transform=Normalize(d=2, bounds=bounds_tensor),
        outcome_transform=Standardize(m=1),
    )
    return gp, train_X, train_Y, bounds_tensor


def _tiny_multi_objective_model():
    from botorch.models import ModelListGP, SingleTaskGP
    from botorch.models.transforms import Normalize, Standardize

    torch.manual_seed(0)
    train_X = torch.rand(6, 2, dtype=torch.double)
    train_Y_list = [
        train_X.sum(dim=1, keepdim=True) + 0.05 * torch.randn(6, 1, dtype=torch.double),
        (1.0 - train_X).sum(dim=1, keepdim=True) + 0.05 * torch.randn(6, 1, dtype=torch.double),
    ]
    bounds_tensor = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)
    gps = [
        SingleTaskGP(
            train_X, y,
            input_transform=Normalize(d=2, bounds=bounds_tensor),
            outcome_transform=Standardize(m=1),
        )
        for y in train_Y_list
    ]
    return ModelListGP(*gps), train_X, train_Y_list, bounds_tensor


def _candidate_for(acq_name: str) -> torch.Tensor:
    multi = acq_name in {"qehvi", "qnehvi", "qlogehvi", "qlognehvi"}
    if multi:
        gp, train_X, train_Y, bounds_tensor = _tiny_multi_objective_model()
        best_f = None
        ref_point = np.array([-1.0, -1.0])
    else:
        gp, train_X, train_Y, bounds_tensor = _tiny_single_objective_model()
        best_f = float(train_Y.max())
        ref_point = None
    bounds = bo_sim.Bounds(low=np.zeros(2), high=np.ones(2))
    return bo_sim.get_botorch_candidate(
        gp_model=gp,
        acq_config=bo_sim.AcquisitionConfig(name=acq_name),
        bounds=bounds,
        bounds_tensor=bounds_tensor,
        best_f=best_f,
        num_restarts=2,
        raw_samples=8,
        maxiter=5,
        mc_samples=8,
        candidate_pool=16,
        rng=np.random.default_rng(0),
        train_X=train_X,
        train_Y=train_Y,
        ref_point=ref_point,
    )


@pytest.mark.parametrize(
    "acq_name",
    ["ei", "logei", "pi", "logpi", "ucb", "greedy", "qei", "qucb", "qehvi", "qnehvi", "qlogehvi", "qlognehvi"],
)
def test_botorch_acquisition_constructs_and_yields_candidate(acq_name: str) -> None:
    candidate = _candidate_for(acq_name)
    assert candidate.shape[-1] == 2
    assert torch.isfinite(candidate).all()
