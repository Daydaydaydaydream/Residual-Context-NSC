"""Stage 2 contract and legacy-interface regression anchors."""

import math

import pytest

import cs5491_nsc.student_score as scoring
from cs5491_nsc import (
    TransformerLayerSpec,
    ablation,
    layer_specs_from_config,
    scale_normalized_config,
    scale_normalized_score,
    score,
    score_config,
    score_transformer,
)


def test_all_archived_configs_are_finite_nonnegative(archived_configs):
    for config in archived_configs.values():
        value = scale_normalized_config(config)
        assert math.isfinite(value) and value >= 0
        assert value == scale_normalized_score(layer_specs_from_config(config))
    assert scale_normalized_score([]) == 0.0


@pytest.mark.parametrize(
    "d,heads,narrow,wide", [(128, 4, 256, 512), (256, 8, 512, 1024), (64, 1, 32, 256)]
)
@pytest.mark.parametrize("prefix", [0, 3, 10])
def test_wider_ffn_first_scores_higher(d, heads, narrow, wide, prefix):
    early = TransformerLayerSpec(d, heads, wide)
    late = TransformerLayerSpec(d, heads, narrow)
    common = [late] * prefix
    forward = scale_normalized_score([*common, early, late])
    reverse = scale_normalized_score([*common, late, early])
    assert forward - reverse > 1e-8 * max(forward, reverse)


def test_each_matrix_uses_critical_scale_and_both_terms_get_depth_weight(monkeypatch):
    calls = []

    def fake_psi(m, n, sigma):
        calls.append((m, n, sigma))
        assert sigma**2 * max(m, n) == pytest.approx(1.0, abs=1e-15)
        return 1.0

    monkeypatch.setattr(scoring, "psi_mp", fake_psi)
    # Different FFN aspect ratios exercise max(m,n) on either side.
    value = scale_normalized_score(
        [TransformerLayerSpec(64, 4, 256), TransformerLayerSpec(128, 8, 32)]
    )
    assert [(m, n) for m, n, _ in calls] == [
        (64, 16),
        (64, 64),
        (64, 256),
        (128, 16),
        (128, 128),
        (128, 32),
    ]
    assert value == pytest.approx(15 + 27 / math.sqrt(2))


@pytest.mark.parametrize(
    "layer",
    [
        TransformerLayerSpec(0, 4, 256),
        TransformerLayerSpec(128, 0, 256),
        TransformerLayerSpec(128, 4, -1),
        TransformerLayerSpec(130, 4, 256),
        TransformerLayerSpec(True, 1, 32),
    ],
)
def test_invalid_layers_rejected(layer):
    with pytest.raises(ValueError):
        scale_normalized_score([layer])


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({}, 121.94250835752447),
        ({"beta": 0}, 121.8201698040171),
        ({"beta": -100}, 112.10184474086404),
        ({"beta": -100, "form": "exponential"}, 111.03022330545298),
        ({"beta": -1, "scope": "joint"}, 121.6316692732259),
    ],
)
def test_legacy_scores_unchanged_after_stage2(reorder_configs, kwargs, expected):
    config, _ = reorder_configs
    before = score(config, **kwargs)
    scale_normalized_config(config)  # Also exercise the shared MP cache.
    assert score(config, **kwargs) == before
    assert before == pytest.approx(expected, rel=1e-12)
    assert score_config(config, **kwargs) == before
    assert score_transformer(layer_specs_from_config(config), **kwargs) == before
    assert score(config) == score(
        config, beta=1.0, init_std=0.02, form="signed", scope="ffn"
    )
    assert ablation(config) == score(config, beta=0)
