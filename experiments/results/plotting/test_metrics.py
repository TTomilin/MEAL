"""Offline continual-learning metric checks without training or accelerator fixtures."""

import numpy as np
import pytest

from experiments.results.plotting.utils.metrics import average_forward_transfer, task_auc


@pytest.mark.parametrize("n", [1, 2, 5, 20])
def test_constant_performance_is_independent_of_sampling(n):
    assert task_auc(np.full(n, 7.0)) == pytest.approx(7.0)


def test_linear_curve_and_empty_history():
    assert task_auc(np.array([0, 2, 4])) == pytest.approx(2.0)
    assert task_auc(np.array([])) == 0.0


def test_resampling_baseline_does_not_create_transfer():
    training = np.array([1., 3., 2., 6.])
    baselines = [np.linspace(1, 3, 5), np.linspace(2, 6, 10)]
    assert average_forward_transfer(training, 2, 2, baselines) == pytest.approx(0.0)


def test_missing_training_window_is_not_a_total_loss():
    baseline = np.ones(3)
    assert average_forward_transfer(np.ones(3), 3, 2, [baseline, baseline]) == pytest.approx(0.0)
    assert np.isnan(average_forward_transfer(np.array([]), 3, 1, [baseline]))


def test_plasticity_uses_raw_integral():
    from experiments.results.plotting.plasticity_metrics import _auc

    assert _auc(np.array([2., 2., 2.]), sigma=0) == 4.0


def test_zero_baseline_and_missing_baseline_are_skipped():
    curves = [np.zeros(2), None, np.ones(2)]
    assert average_forward_transfer(np.full(6, 2.), 2, 3, curves) == pytest.approx(1.0)


def test_variation_report_averages_over_intervals(tmp_path):
    from experiments.results.plotting.variations import generate_summary_report

    data = {"base": {"ippo": {"seed1": np.full(2, 4.), "seed2": np.full(7, 4.)}}}
    generate_summary_report(data, ["ippo"], ["base"], tmp_path)
    report = (tmp_path / "summary_report.md").read_text()
    assert "Learning Efficiency (AUC): 4.000 ± 0.000" in report
