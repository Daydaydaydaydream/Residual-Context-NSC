"""Course-project scores built on the upstream NSC MP utility.

The course starter groups each layer's scored matrices as

    A_l = 3 H_l psi_MP(d, d / H_l, s) + psi_MP(d, d, s)
    F_l = 2 psi_MP(d, f_l, s)
    q_l = 0.5 d f_l s^4

with the fixed initialization convention s = 0.02. This module keeps that
grouping and adds a signed layer-order context weight. With

    Q_l = sum_{j < l} q_j
    w(Q; beta) = 1 + beta Q / (1 + |beta| Q)
    S(beta) = sum_l [A_l + w(Q_l; beta) F_l],

beta = 0 is the original additive NSC (the ablation), beta < 0 damps later FFN
capacity, and beta > 0 amplifies it. For Q >= 0 the weight is bounded by
0 < w < 2, satisfies w(0; beta) = 1, and therefore leaves the first layer
untouched. The limits for a layer with Q > 0 are w -> 0 as beta -> -inf and
w -> 2 as beta -> +inf.

Two controls isolate the weighting scope and the functional form:

* scope="joint" applies the same weight to A_l + F_l instead of only F_l
  (joint attention/FFN weighting).
* form="exponential" uses a bounded signed exponential: exp(-|beta| Q) for
  beta < 0 and its reflection 2 - exp(-|beta| Q) for beta > 0. It has the same
  first-order behaviour and (0, 2) range as the main form, but a different tail.

The load proxy is a structural feature. It is motivated by the second-moment
ratio of a bias-free, unnormalized ReLU branch, but it is not accumulated
activation variance in the archived Post-LN models.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .nsc_utils import psi_mp

#: Fixed initialization standard deviation used by the course starter.
COURSE_INIT_STD = 0.02

#: Provisional main-setting value; freeze the development-selected value later.
DEFAULT_BETA = 1.0

#: Signed beta values declared in the project plan.
#: Ordered by |beta|, with the negative sign first to match the tie rule.
BETA_CANDIDATES = (
    0.0,
    -0.1,
    0.1,
    -1.0,
    1.0,
    -10.0,
    10.0,
    -100.0,
    100.0,
    -1000.0,
    1000.0,
)

WEIGHT_FORMS = ("signed", "exponential")
WEIGHT_SCOPES = ("ffn", "joint")

_UNSET = object()


@dataclass(frozen=True)
class TransformerLayerSpec:
    """Describe the scored matrices in one dense decoder block.

    Dimension constraints are checked when scoring or parsing a config.

    Attributes:
        hidden_width: Residual width d, a positive integer.
        heads: Positive attention head count H, which must divide d.
        ffn_width: Positive FFN width f_l.
    """

    hidden_width: int
    heads: int
    ffn_width: int


def _validate_positive_int(value: Any, name: str) -> int:
    """Require a strictly positive integer, excluding bool.

    Args:
        value: Value to validate.
        name: Field name used in errors.

    Returns:
        The validated integer.

    Raises:
        ValueError: The value is nonintegral, boolean or nonpositive.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _per_layer(value: Any, n_layer: int, name: str) -> list[int]:
    """Normalize a scalar or sequence to one positive integer per layer.

    Args:
        value: Positive integer or a list or tuple of positive integers.
        n_layer: Expected layer count.
        name: Field name used in errors.

    Returns:
        List of length n_layer.

    Raises:
        ValueError: The type, element values or length are invalid.
    """
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an int or a list of positive ints")
    if isinstance(value, int):
        _validate_positive_int(value, name)
        return [value] * n_layer
    if isinstance(value, (list, tuple)):
        if len(value) != n_layer:
            raise ValueError(f"{name} must have length n_layer={n_layer}")
        return [_validate_positive_int(item, name) for item in value]
    raise ValueError(f"{name} must be an int or a list of positive ints")


def layer_specs_from_config(config: Mapping[str, Any]) -> list[TransformerLayerSpec]:
    """Convert one starter config into ordered layer specifications.

    Args:
        config: Starter mapping with d_model, n_layer, n_head, and d_inner. Width
            and depth are positive integers. Head and inner widths may be scalar or
            lists or tuples of length n_layer.

    Returns:
        A TransformerLayerSpec per layer, in model order.

    Raises:
        ValueError: A required field is missing, a dimension is invalid, or a head
            count does not divide d_model.
    """
    if not isinstance(config, Mapping):
        raise ValueError("config must be a mapping")
    try:
        hidden = _validate_positive_int(config["d_model"], "d_model")
        n_layer = _validate_positive_int(config["n_layer"], "n_layer")
        heads = _per_layer(config["n_head"], n_layer, "n_head")
        inner = _per_layer(config["d_inner"], n_layer, "d_inner")
    except KeyError as exc:
        raise ValueError(f"missing config field: {exc.args[0]}") from exc

    for head_count in heads:
        if hidden % head_count:
            raise ValueError("d_model must be divisible by each head count")
    return [
        TransformerLayerSpec(hidden_width=hidden, heads=head_count, ffn_width=ffn)
        for head_count, ffn in zip(heads, inner)
    ]


def _validate_init_std(init_std: float) -> float:
    """Coerce the initialization scale to a finite, non-negative float.

    Args:
        init_std: Scalar scale or float-convertible input.

    Returns:
        Validated scale.

    Raises:
        ValueError: Conversion fails or the scale is negative or nonfinite.
    """
    try:
        value = float(init_std)
    except (TypeError, ValueError) as exc:
        raise ValueError("init_std must be finite and non-negative") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError("init_std must be finite and non-negative")
    return value


def _validate_beta(beta: float) -> float:
    """Coerce a signed context strength to a finite float.

    Args:
        beta: Scalar or float-convertible input.

    Returns:
        Validated context strength.

    Raises:
        ValueError: Conversion fails or the strength is nonfinite.
    """
    try:
        value = float(beta)
    except (TypeError, ValueError) as exc:
        raise ValueError("beta must be finite") from exc
    if not math.isfinite(value):
        raise ValueError("beta must be finite")
    return value


def _validate_load(prior_load: float) -> float:
    """Coerce an FFN load to a finite, non-negative float.

    Args:
        prior_load: Scalar or float-convertible load.

    Returns:
        Validated load.

    Raises:
        ValueError: Conversion fails or the load is negative or nonfinite.
    """
    try:
        value = float(prior_load)
    except (TypeError, ValueError) as exc:
        raise ValueError("prior load must be finite and non-negative") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError("prior load must be finite and non-negative")
    return value


def _validate_form(form: str) -> str:
    """Check the selected context weight family.

    Args:
        form: Weight family, either "signed" (rational) or "exponential".

    Returns:
        The validated form.

    Raises:
        ValueError: The form is unsupported.
    """
    if form not in WEIGHT_FORMS:
        raise ValueError(f"form must be one of {WEIGHT_FORMS}")
    return form


def _validate_scope(scope: str) -> str:
    """Check which layer capacities receive the context weight.

    Args:
        scope: Use "ffn" to weight F_l only or "joint" to weight A_l + F_l.

    Returns:
        The validated scope.

    Raises:
        ValueError: The scope is unsupported.
    """
    if scope not in WEIGHT_SCOPES:
        raise ValueError(f"scope must be one of {WEIGHT_SCOPES}")
    return scope


def ffn_residual_load(
    hidden_width: int, ffn_width: int, init_std: float = COURSE_INIT_STD
) -> float:
    """Compute the FFN structural load under a ReLU branch model.

    The variance-ratio proxy assumes independent Gaussian matrices, isotropic inputs and no normalization or learned scaling.

    Args:
        hidden_width: Positive residual width d.
        ffn_width: Positive inner width f_l.
        init_std: Finite, non-negative Gaussian initialization standard deviation s.

    Returns:
        q_l = 0.5 * d * f_l * s**4. Zero scale gives zero load.

    Raises:
        ValueError: A dimension or the initialization scale is invalid.
    """
    _validate_positive_int(hidden_width, "hidden_width")
    _validate_positive_int(ffn_width, "ffn_width")
    std = _validate_init_std(init_std)
    return 0.5 * hidden_width * ffn_width * std**4


def layer_capacities(
    layer: TransformerLayerSpec, init_std: float = COURSE_INIT_STD
) -> tuple[float, float, float]:
    """Compute the components of a Stage 1 layer score.

    Args:
        layer: Decoder widths and head count.
        init_std: Finite, non-negative Gaussian initialization standard deviation s.

    Returns:
        (A_l, F_l, q_l), where A_l = 3H psi(d, d/H, s) + psi(d, d, s), F_l = 2
        psi(d, f_l, s), and q_l = 0.5 d f_l s**4.

    Raises:
        ValueError: Dimensions or scale are invalid, including a head count that
            does not divide d.
    """
    d, heads, ffn = layer.hidden_width, layer.heads, layer.ffn_width
    _validate_positive_int(d, "hidden_width")
    _validate_positive_int(heads, "heads")
    _validate_positive_int(ffn, "ffn_width")
    if d % heads:
        raise ValueError("hidden_width must be divisible by heads")
    std = _validate_init_std(init_std)

    head_width = d // heads
    # Group Q, K, and V per head, then add the full output projection.
    attention = 3 * heads * psi_mp(d, head_width, std) + psi_mp(d, d, std)
    ffn_capacity = 2 * psi_mp(d, ffn, std)
    load = 0.5 * d * ffn * std**4
    return attention, ffn_capacity, load


def signed_context_weight(prior_load: float, beta: float) -> float:
    """Compute the rational weight 1 + beta Q / (1 + |beta| Q).

    Args:
        prior_load: Finite, non-negative prefix load Q_l = sum_{j < l} q_j.
        beta: Finite signed context strength. Zero gives additive NSC.

    Returns:
        One if Q or beta is zero. Negative beta damps and positive beta amplifies.
        The theoretical interval is (0, 2), with limits subject to floating-point
        rounding.

    Raises:
        ValueError: Q is invalid or beta is not finite.
    """
    load = _validate_load(prior_load)
    beta = _validate_beta(beta)
    if beta == 0.0 or load == 0.0:
        return 1.0

    scaled = abs(beta) * load
    if beta < 0.0:
        # 1 - x/(1+x) written directly to avoid cancellation for small x.
        return 1.0 / (1.0 + scaled) if math.isfinite(scaled) else 0.0
    fraction = scaled / (1.0 + scaled) if math.isfinite(scaled) else 1.0
    return 1.0 + fraction


def exponential_context_weight(prior_load: float, beta: float) -> float:
    """Compute the bounded signed exponential weight.

    Args:
        prior_load: Finite, non-negative prefix load Q_l = sum_{j < l} q_j.
        beta: Finite signed context strength. Zero gives additive NSC.

    Returns:
        exp(-|beta| Q) for beta < 0 and 2 - exp(-|beta| Q) for beta > 0. Returns one
        if Q or beta is zero. Extreme inputs can reach the floating-point limits 0
        and 2.

    Raises:
        ValueError: Q is invalid or beta is not finite.
    """
    load = _validate_load(prior_load)
    beta = _validate_beta(beta)
    if beta == 0.0 or load == 0.0:
        return 1.0

    scaled = abs(beta) * load
    if beta < 0.0:
        return math.exp(-scaled) if math.isfinite(scaled) else 0.0
    # 2 - exp(-x) = 1 - expm1(-x), which is stable for small x.
    return 1.0 - math.expm1(-scaled)


def _context_weight(prior_load: float, beta: float, form: str) -> float:
    """Dispatch to the selected weight implementation.

    Args:
        prior_load: Finite, non-negative prefix load Q_l = sum_{j < l} q_j.
        beta: Finite signed context strength. Zero gives additive NSC.
        form: Previously validated weight family.

    Returns:
        The layer weight w(Q_l; beta).
    """
    if form == "signed":
        return signed_context_weight(prior_load, beta)
    return exponential_context_weight(prior_load, beta)


def layer_order_weights(
    ffn_residual_loads: Sequence[float],
    beta: float = DEFAULT_BETA,
    form: str = "signed",
) -> list[float]:
    """Compute layer weights from prefix FFN loads.

    Args:
        ffn_residual_loads: Finite, non-negative q_l values, one for each layer.
        beta: Finite signed context strength. Zero gives additive NSC.
        form: Weight family, either "signed" (rational) or "exponential".

    Returns:
        One weight per layer. The first is one and an empty input returns an empty
        list.

    Raises:
        ValueError: The form, strength, or a load is invalid.
    """
    _validate_form(form)
    _validate_beta(beta)
    weights = []
    prior_load = 0.0
    for load in ffn_residual_loads:
        weights.append(_context_weight(prior_load, beta, form))
        prior_load += _validate_load(load)
    return weights


def weighted_layer_score(
    attention_capacities: Sequence[float],
    ffn_capacities: Sequence[float],
    ffn_residual_loads: Sequence[float],
    beta: float = DEFAULT_BETA,
    form: str = "signed",
    scope: str = "ffn",
) -> float:
    """Aggregate capacities using the selected context weight.

    Args:
        attention_capacities: Finite, non-negative A_l values.
        ffn_capacities: Finite, non-negative F_l values in the same layer order.
        ffn_residual_loads: Finite, non-negative q_l values, one for each layer.
        beta: Finite signed context strength. Zero gives additive NSC.
        form: Weight family, either "signed" (rational) or "exponential".
        scope: Use "ffn" to weight F_l only or "joint" to weight A_l + F_l.

    Returns:
        Sum of A_l + w(Q_l) F_l for "ffn", or of w(Q_l) (A_l + F_l) for "joint".
        Empty sequences give zero.

    Raises:
        ValueError: Sequence lengths differ, inputs are invalid, or the result is
            nonfinite.
    """
    n = len(attention_capacities)
    if len(ffn_capacities) != n or len(ffn_residual_loads) != n:
        raise ValueError("all per-layer sequences must have the same length")
    _validate_form(form)
    _validate_scope(scope)
    _validate_beta(beta)

    total = 0.0
    prior_load = 0.0
    for attention, ffn, load in zip(
        attention_capacities, ffn_capacities, ffn_residual_loads
    ):
        try:
            attention = float(attention)
            ffn = float(ffn)
            load = float(load)
        except (TypeError, ValueError) as exc:
            raise ValueError("capacities and residual loads must be finite") from exc
        if not all(math.isfinite(value) for value in (attention, ffn, load)):
            raise ValueError("capacities and residual loads must be finite")
        if attention < 0 or ffn < 0 or load < 0:
            raise ValueError("capacities and residual loads must be non-negative")

        # Use only earlier layers in Q_l; add the current q_l after scoring.
        weight = _context_weight(prior_load, beta, form)
        if scope == "ffn":
            total += attention + weight * ffn
        else:
            total += weight * (attention + ffn)
        prior_load += load

    if not math.isfinite(total):
        raise ValueError("score must be finite")
    return total


def signed_ffn_score(
    attention_capacities: Sequence[float],
    ffn_capacities: Sequence[float],
    ffn_residual_loads: Sequence[float],
    beta: float = DEFAULT_BETA,
) -> float:
    """Score layers with the rational weight on FFN capacity.

    Args:
        attention_capacities: Finite, non-negative A_l values.
        ffn_capacities: Finite, non-negative F_l values in the same layer order.
        ffn_residual_loads: Finite, non-negative q_l values, one for each layer.
        beta: Finite signed context strength. Zero gives additive NSC.

    Returns:
        Sum of A_l + w(Q_l) F_l. Empty sequences give zero.

    Raises:
        ValueError: Inputs are invalid or the total is nonfinite.
    """
    return weighted_layer_score(
        attention_capacities,
        ffn_capacities,
        ffn_residual_loads,
        beta=beta,
        form="signed",
        scope="ffn",
    )


def joint_weighted_score(
    attention_capacities: Sequence[float],
    ffn_capacities: Sequence[float],
    ffn_residual_loads: Sequence[float],
    beta: float = DEFAULT_BETA,
) -> float:
    """Score layers with the rational weight on both components.

    Args:
        attention_capacities: Finite, non-negative A_l values.
        ffn_capacities: Finite, non-negative F_l values in the same layer order.
        ffn_residual_loads: Finite, non-negative q_l values, one for each layer.
        beta: Finite signed context strength. Zero gives additive NSC.

    Returns:
        Sum of w(Q_l) (A_l + F_l). Empty sequences give zero.

    Raises:
        ValueError: Inputs are invalid or the total is nonfinite.
    """
    return weighted_layer_score(
        attention_capacities,
        ffn_capacities,
        ffn_residual_loads,
        beta=beta,
        form="signed",
        scope="joint",
    )


def exponential_decay_score(
    attention_capacities: Sequence[float],
    ffn_capacities: Sequence[float],
    ffn_residual_loads: Sequence[float],
    beta: float = DEFAULT_BETA,
) -> float:
    """Score layers with the signed exponential weight on FFN capacity.

    Args:
        attention_capacities: Finite, non-negative A_l values.
        ffn_capacities: Finite, non-negative F_l values in the same layer order.
        ffn_residual_loads: Finite, non-negative q_l values, one for each layer.
        beta: Finite signed context strength. Zero gives additive NSC.

    Returns:
        Sum of A_l + w_exp(Q_l) F_l. Empty sequences give zero.

    Raises:
        ValueError: Inputs are invalid or the total is nonfinite.
    """
    return weighted_layer_score(
        attention_capacities,
        ffn_capacities,
        ffn_residual_loads,
        beta=beta,
        form="exponential",
        scope="ffn",
    )


def residual_context_score(
    attention_capacities: Sequence[float],
    ffn_capacities: Sequence[float],
    ffn_residual_loads: Sequence[float],
    alpha: float = 1.0,
) -> float:
    """Compute the legacy reciprocal damping score.

    Args:
        attention_capacities: Finite, non-negative A_l values.
        ffn_capacities: Finite, non-negative F_l values in the same layer order.
        ffn_residual_loads: Finite, non-negative q_l values, one for each layer.
        alpha: Finite, non-negative legacy damping strength.

    Returns:
        Sum of A_l + F_l / (1 + alpha Q_l), equivalent to beta = -alpha. Empty
        sequences give zero.

    Raises:
        ValueError: Inputs are invalid or the total is nonfinite.
    """
    try:
        value = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("alpha must be finite and non-negative") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError("alpha must be finite and non-negative")
    return weighted_layer_score(
        attention_capacities,
        ffn_capacities,
        ffn_residual_loads,
        beta=-value,
        form="signed",
        scope="ffn",
    )


def additive_ablation(
    attention_capacities: Sequence[float],
    ffn_capacities: Sequence[float],
    ffn_residual_loads: Sequence[float],
) -> float:
    """Compute the additive NSC ablation.

    Args:
        attention_capacities: Finite, non-negative A_l values.
        ffn_capacities: Finite, non-negative F_l values in the same layer order.
        ffn_residual_loads: Finite, non-negative q_l values, one for each layer.

    Returns:
        Sum of A_l + F_l. The supplied q_l values are validated and do not affect
        the result. Empty sequences give zero.

    Raises:
        ValueError: Inputs are invalid or the total is nonfinite.
    """
    return weighted_layer_score(
        attention_capacities,
        ffn_capacities,
        ffn_residual_loads,
        beta=0.0,
        form="signed",
        scope="ffn",
    )


def score_transformer(
    layers: Sequence[TransformerLayerSpec],
    init_std: float = COURSE_INIT_STD,
    beta: float | object = _UNSET,
    *,
    alpha: float | None = None,
    form: str = "signed",
    scope: str = "ffn",
) -> float:
    """Compute a Stage 1 score from decoder layer specifications.

    Args:
        layers: Layer specifications in input-to-output order.
        init_std: Finite, non-negative Gaussian initialization standard deviation s.
        beta: Finite signed context strength. Zero gives additive NSC. Defaults to
            DEFAULT_BETA when omitted.
        alpha: Legacy non-negative damping strength. Maps to beta = -alpha; supply
            only one of alpha and beta.
        form: Weight family, either "signed" (rational) or "exponential".
        scope: Use "ffn" to weight F_l only or "joint" to weight A_l + F_l.

    Returns:
        Weighted sum from weighted_layer_score, or zero for an empty model.

    Raises:
        ValueError: The layer dimensions or score settings are invalid.
    """
    if alpha is not None:
        if beta is not _UNSET:
            raise ValueError("pass only one of beta and alpha")
        try:
            value = float(alpha)
        except (TypeError, ValueError) as exc:
            raise ValueError("alpha must be finite and non-negative") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError("alpha must be finite and non-negative")
        beta = -value
    elif beta is _UNSET:
        beta = DEFAULT_BETA

    capacities = [layer_capacities(layer, init_std) for layer in layers]
    attention, ffn, loads = zip(*capacities) if capacities else ((), (), ())
    return weighted_layer_score(
        attention,
        ffn,
        loads,
        beta=beta,
        form=form,
        scope=scope,
    )


def original_nsc_score(
    layers: Sequence[TransformerLayerSpec], init_std: float = COURSE_INIT_STD
) -> float:
    """Compute the course additive NSC over selected projections.

    Args:
        layers: Layer specifications in input-to-output order.
        init_std: Finite, non-negative Gaussian initialization standard deviation s.

    Returns:
        Sum of A_l + F_l, or zero for an empty model.

    Raises:
        ValueError: A layer dimension or scale used to score it is invalid.
    """
    capacities = [layer_capacities(layer, init_std) for layer in layers]
    attention, ffn, loads = zip(*capacities) if capacities else ((), (), ())
    return weighted_layer_score(
        attention,
        ffn,
        loads,
        beta=0.0,
        form="signed",
        scope="ffn",
    )


def score_config(
    config: Mapping[str, Any],
    beta: float = DEFAULT_BETA,
    init_std: float = COURSE_INIT_STD,
    form: str = "signed",
    scope: str = "ffn",
) -> float:
    """Score one starter configuration with the Stage 1 rule.

    Args:
        config: Starter mapping with d_model, n_layer, n_head, and d_inner.
        beta: Finite signed context strength. Zero gives additive NSC.
        init_std: Finite, non-negative Gaussian initialization standard deviation s.
        form: Weight family, either "signed" (rational) or "exponential".
        scope: Use "ffn" to weight F_l only or "joint" to weight A_l + F_l.

    Returns:
        Stage 1 weighted sum for the parsed layers.

    Raises:
        ValueError: The configuration or scoring settings are invalid.
    """
    return score_transformer(
        layer_specs_from_config(config),
        init_std=init_std,
        beta=beta,
        form=form,
        scope=scope,
    )


def ablation_config(
    config: Mapping[str, Any], init_std: float = COURSE_INIT_STD
) -> float:
    """Score one starter configuration at beta = 0.

    Args:
        config: Starter mapping with d_model, n_layer, n_head, and d_inner.
        init_std: Finite, non-negative Gaussian initialization standard deviation s.

    Returns:
        Additive NSC score, sum of A_l + F_l.

    Raises:
        ValueError: The configuration or scale is invalid.
    """
    return original_nsc_score(layer_specs_from_config(config), init_std=init_std)


def score(
    config: Mapping[str, Any],
    beta: float = DEFAULT_BETA,
    init_std: float = COURSE_INIT_STD,
    form: str = "signed",
    scope: str = "ffn",
) -> float:
    """Score a starter configuration via score_config.

    Args:
        config: Starter mapping with d_model, n_layer, n_head, and d_inner.
        beta: Finite signed context strength. Zero gives additive NSC.
        init_std: Finite, non-negative Gaussian initialization standard deviation s.
        form: Weight family, either "signed" (rational) or "exponential".
        scope: Use "ffn" to weight F_l only or "joint" to weight A_l + F_l.

    Returns:
        Stage 1 weighted sum for the parsed layers.

    Raises:
        ValueError: The configuration or scoring settings are invalid.
    """
    return score_config(config, beta=beta, init_std=init_std, form=form, scope=scope)


def ablation(config: Mapping[str, Any], init_std: float = COURSE_INIT_STD) -> float:
    """Score the additive baseline via ablation_config.

    Args:
        config: Starter mapping with d_model, n_layer, n_head, and d_inner.
        init_std: Finite, non-negative Gaussian initialization standard deviation s.

    Returns:
        Additive NSC score, sum of A_l + F_l.

    Raises:
        ValueError: The configuration or scale is invalid.
    """
    return ablation_config(config, init_std=init_std)


def scale_normalized_score(layers: Sequence[TransformerLayerSpec]) -> float:
    """Compute Stage 2 with matrix-local scales and depth weighting.

    Projection grouping matches Stage 1, with s = 1 / sqrt(max(m, n)) chosen per psi_mp call so s**2 * max(m, n) = 1 up to rounding.
    The depth factor is a fixed structural prior for these archived Post-LN models.

    Args:
        layers: Layer specifications in input-to-output order.

    Returns:
        Sum over one-based layers of (A_l + F_l) / sqrt(l), or zero for no layers.

    Raises:
        ValueError: A dimension or head count is invalid or the total is nonfinite.
    """
    return _critical_scale_score(layers, depth_decay=True)


def scale_only_score(layers: Sequence[TransformerLayerSpec]) -> float:
    """Sum matrix-local MP capacities over validated layer specs in model order."""
    return _critical_scale_score(layers, depth_decay=False)


def depth_only_score(layers: Sequence[TransformerLayerSpec]) -> float:
    """Sum fixed-scale layer capacities divided by the square root of layer depth."""
    total = 0.0
    for depth, layer in enumerate(layers, start=1):
        attention, ffn, _ = layer_capacities(layer)
        total += (attention + ffn) / math.sqrt(depth)
    if not math.isfinite(total):
        raise ValueError("score must be finite")
    return total


def _critical_scale_score(
    layers: Sequence[TransformerLayerSpec], *, depth_decay: bool
) -> float:
    total = 0.0
    for depth, layer in enumerate(layers, start=1):
        d = _validate_positive_int(layer.hidden_width, "hidden_width")
        heads = _validate_positive_int(layer.heads, "heads")
        ffn = _validate_positive_int(layer.ffn_width, "ffn_width")
        if d % heads:
            raise ValueError("hidden_width must be divisible by heads")
        head_width = d // heads
        attention = 3 * heads * psi_mp(d, head_width, 1 / math.sqrt(max(d, head_width)))
        attention += psi_mp(d, d, 1 / math.sqrt(d))
        # Up and down FFN projections share capacity by transpose symmetry.
        ffn_capacity = 2 * psi_mp(d, ffn, 1 / math.sqrt(max(d, ffn)))
        total += (attention + ffn_capacity) / (math.sqrt(depth) if depth_decay else 1)
    if not math.isfinite(total):
        raise ValueError("score must be finite")
    return total


def scale_normalized_config(config: Mapping[str, Any]) -> float:
    """Score a starter configuration with the zero-tuning Stage 2 rule.

    Args:
        config: Starter mapping with d_model, n_layer, n_head, and d_inner.

    Returns:
        Matrix-normalized, depth-weighted score from scale_normalized_score.

    Raises:
        ValueError: The config is invalid or the result is nonfinite.
    """
    return scale_normalized_score(layer_specs_from_config(config))
