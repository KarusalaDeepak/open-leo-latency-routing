import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from open_leo_latency_routing.optimization.calibrated_risk import (
    add_calibrated_mixture_risk_scores,
    fit_expert_calibration,
)
from scripts.run_wetlinks_longitudinal_validation import (
    _attach_paired_residual_covariance,
    _reference_decimal,
    _risk_diagnostics,
    _time_split,
)


def test_wetlinks_reference_arithmetic_and_one_sided_cutoff():
    assert _reference_decimal("60.998999999999995") == 60.999
    assert _reference_decimal("-2.5e-2") == -0.025
    assert np.isnan(_reference_decimal(""))
    # Only 1.282 (not 1.645) puts the residual of 1.4 outside the envelope.
    predictions = pd.DataFrame({
        "target_next": [0.0, 1.0, 1.4, 2.0],
        "pred_calibrated_fusion": np.zeros(4),
        "pred_disagreement_normalized": [1, 2, 3, 4],
        "pred_mixture_std": np.ones(4),
    })
    risk = _risk_diagnostics(predictions)
    assert risk["gaussian_z"] == pytest.approx(1.2815515655446004)
    assert risk["empirical_upper_coverage"] == 0.5


@pytest.mark.skipif(not os.getenv("WETLINKS_SOURCE_DIR"), reason="requires public site tables")
def test_figure_s2_from_source_measurements(tmp_path):
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    bins = tmp_path / "bins.csv"
    subprocess.run([sys.executable, str(scripts / "build_wetlinks_longitudinal_table.py"),
                    "--input-dir", os.environ["WETLINKS_SOURCE_DIR"], "--output", str(bins)], check=True)
    subprocess.run([sys.executable, str(scripts / "run_wetlinks_longitudinal_validation.py"),
                    "--time-bins", str(bins), "--output-dir", str(tmp_path)], check=True)
    metrics = pd.read_csv(tmp_path / "late_holdout_model_metrics.csv").set_index("model")
    assert metrics.rows.eq(7596).all()
    np.testing.assert_allclose(
        metrics.loc[["persistence", "temporal_ridge", "context_ridge", "calibrated_fusion"], "mae_ms"],
        [5.022307135334387, 3.9028434733133452, 4.084503204153174, 3.90345039696935],
        rtol=0, atol=1e-8,
    )
    sites = pd.read_csv(tmp_path / "cross_site_transfer_summary.csv").set_index("held_out_target_site")
    assert sites.test_rows.eq(3798).all()
    np.testing.assert_allclose(
        sites.loc[["wetlinks/utwente", "wetlinks/uos-rz"],
                  ["persistence_mae_ms", "transferred_temporal_mae_ms"]],
        [[4.960521, 3.842693], [5.084094, 4.043972]], rtol=0, atol=1e-6,
    )
    risk = pd.read_csv(tmp_path / "risk_diagnostics.csv").iloc[0]
    np.testing.assert_allclose(
        [risk.spearman_disagreement_vs_absolute_error, risk.high_error_detection_auroc,
         risk.empirical_upper_coverage],
        [0.0130858235907571, 0.5007836039459068, 0.9331226961558715], rtol=0, atol=1e-9,
    )


def test_wetlinks_builder_marks_distributed_sites_as_non_policy_data(tmp_path):
    from scripts.build_wetlinks_longitudinal_table import build_table

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    base = {
        "timestamp_end": ["2024-01-01 00:00:49", "2024-01-01 00:05:49"],
        "server": ["example", "example"],
        "ping_packet_loss": [0.0, 4.0],
        "ping_packets_send": [250, 250],
        "ping_avg": [50.0, 55.0],
        "ping_worst": [80.0, 90.0],
        "ping_stddev": [5.0, 6.0],
        "download": [100e6, 90e6],
        "upload": [10e6, 9e6],
    }
    for site in ("site_a", "site_b"):
        frame = pd.DataFrame(
            {
                **base,
                "site_name": [site, site],
                "timestamp_start": [
                    "2024-01-01 00:00:00",
                    "2024-01-01 00:05:00",
                ],
            }
        )
        frame.to_csv(input_dir / f"analysis_data_{site}.csv", index=False)

    table, metadata = build_table(Path(input_dir), bin_minutes=5)

    assert len(table) == 4
    assert metadata["shared_epoch_count"] == 2
    assert metadata["has_temporally_concurrent_candidates"] is False
    assert metadata["supports_candidate_outcome_shadow_replay"] is False
    assert metadata["supports_literal_single_controller_steering"] is False
    assert metadata["candidate_set_semantics"] == (
        "distributed_observations_not_interchangeable_paths"
    )
    assert table["observed_replies"].min() == 240.0
    assert sorted(table["bin_epoch"].unique().tolist()) == [
        1704067200,
        1704067500,
    ]
    assert table.groupby("relative_path")["bin_epoch"].diff().dropna().eq(300).all()


def test_wetlinks_fusion_uses_paired_calibration_residual_covariance():
    truth = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
    temporal_prediction = truth - np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    context_prediction = truth - np.array([2.0, 4.0, 3.0, 7.0, 8.0])
    temporal = fit_expert_calibration(truth, temporal_prediction)
    context = fit_expert_calibration(truth, context_prediction)
    temporal, context = _attach_paired_residual_covariance(
        temporal,
        context,
        truth,
        temporal_prediction,
        context_prediction,
    )

    covariance = temporal.paired_residual_covariance_ms2
    assert covariance != 0.0
    assert context.paired_residual_covariance_ms2 == covariance

    output = add_calibrated_mixture_risk_scores(
        pd.DataFrame({"pred_forecast": [25.0], "pred_graph": [35.0]}),
        temporal,
        context,
    )
    temporal_weight = float(output["temporal_expert_weight"].iloc[0])
    context_weight = float(output["graph_expert_weight"].iloc[0])
    expected_variance = (
        temporal_weight**2 * float(temporal.residual_variance_ms2)
        + context_weight**2 * float(context.residual_variance_ms2)
        + 2.0 * temporal_weight * context_weight * covariance
    )
    assert np.isclose(
        float(output["pred_fusion_error_std"].iloc[0]) ** 2,
        expected_variance,
    )


def test_wetlinks_time_split_closes_global_future_target_boundaries():
    rows = []
    for relative_path in ("site_a", "site_b"):
        for epoch in range(20):
            rows.append(
                {
                    "relative_path": relative_path,
                    "bin_epoch": epoch,
                    "target_next_bin_epoch": epoch + 1,
                    "target_available_2": 1,
                    "target_cumulative_2": 20.0,
                    "target_mean_2": 10.0,
                    "target_end_bin_epoch_2": epoch + 2,
                }
            )
    frame = pd.DataFrame(rows)

    train, calibration, selection, test, metadata = _time_split(frame)

    # The last current epoch in each internal block is excluded because its
    # one-step label belongs to the following wall-clock block.
    assert not train["bin_epoch"].eq(11).any()
    assert not calibration["bin_epoch"].eq(14).any()
    assert not selection["bin_epoch"].eq(16).any()
    assert test["bin_epoch"].min() == 17
    # A longer endpoint crossing the same boundary is cleared without deleting
    # the row when its one-step label remains closed.
    train_epoch_10 = train["bin_epoch"].eq(10)
    assert train.loc[train_epoch_10, "target_available_2"].eq(0).all()
    assert train.loc[
        train_epoch_10,
        ["target_cumulative_2", "target_mean_2"],
    ].isna().all().all()
    assert metadata["global_wall_clock_partitions"] is True
    assert metadata["future_target_boundary_guard"] is True
    assert metadata["one_step_boundary_crossing_rows_removed"] == 6
