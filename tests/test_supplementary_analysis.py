"""Statistical checks independent of the bootstrap implementation."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import kendalltau, spearmanr

SPEC = importlib.util.spec_from_file_location(
    "supplementary",
    Path(__file__).resolve().parents[1] / "scripts/supplementary_analysis.py",
)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def test_weighted_pairs_match_explicit_resample_with_ties():
    scores = np.array([1.0, 1.0, 3.0, 4.0])
    quality = np.array([4.0, 2.0, 2.0, 1.0])
    counts = np.array([2, 0, 3, 1])
    pairs = np.triu_indices(4, 1)
    sample = np.repeat(np.arange(4), counts)
    actual = analysis.metrics(scores, quality, pairs, pairs, counts)
    assert actual[0] == pytest.approx(
        spearmanr(scores[sample], quality[sample]).statistic
    )
    assert actual[1] == pytest.approx(
        kendalltau(scores[sample], quality[sample]).statistic
    )
    # Enumerate distinct original-ID copies; same-ID pairs must not enter.
    expanded = [(i, j) for a, i in enumerate(sample) for j in sample[:a] if i != j]
    expected = analysis.evaluator.pair_summary(
        scores.tolist(), quality.tolist(), expanded
    )
    assert actual[2] == pytest.approx(expected["tau_b"])


def test_undefined_metrics_are_not_zero():
    counts = np.array([3, 0, 0])
    pairs = np.triu_indices(3, 1)
    assert (
        analysis.metrics(np.arange(3), np.arange(3), pairs, pairs, counts) == [None] * 3
    )
    summary = analysis.interval([None, None], None)
    assert summary["ci95"] is None
    assert summary["undefined_fraction"] == 1


def test_shared_draws_zero_ablation_delta_and_reproducibility():
    values = np.array([1.0, 2.0, 3.0, 4.0])
    args = (
        {"original_nsc": values, "ablation": values.copy()},
        values,
        np.array([64, 64, 128, 128]),
        np.array([10.0, 10.0, 20.0, 20.0]),
        30,
        42,
    )
    result = analysis.bootstrap(*args)
    assert result == analysis.bootstrap(*args)
    assert result["strata"] == {"64": 2, "128": 2}
    for metric in analysis.METRICS:
        assert result["methods"]["ablation"][metric]["delta_vs_nsc"]["ci95"] == [
            0.0,
            0.0,
        ]


def test_grouping_retains_empty_budgets_and_marks_small_pools():
    signature = dict(zip(analysis.FIELDS, [True, 100, 64, 64, 4, [10], True, [False]]))
    configs = {"a": signature, "b": {**signature, "d_embed": 128}}
    resources = {
        "a": {"total": 15_000_000, "AdaEmb": 3_000_000},
        "b": {"total": 60_000_000, "AdaEmb": 30_000_000},
    }
    rows = analysis.embedding_groups(
        ["a", "b"],
        configs,
        resources,
        {"original_nsc": np.array([1.0, 2.0])},
        np.array([2.0, 1.0]),
    )
    assert len(rows) == 8
    assert all(row["ranking"] == {} for row in rows)
    assert sum(row["n"] == 0 for row in rows) == 5
    populated = next(row for row in rows if row["n"])
    assert populated["embedding_fraction"]["median"] == 0.2
    assert populated["selection"][0]["status"] == "descriptive"
    assert populated["selection"][1]["status"] == "not_evaluable"
