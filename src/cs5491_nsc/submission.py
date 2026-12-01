"""Starter-compatible score(config) and ablation(config) entry points.

The course evaluator imports a student module and calls these two functions with
one archived configuration dictionary. This module is the thin adapter between
that interface and the project scoring primitives.

Environment variables select the main setting and the two controls without
editing code between runs:

* NSC_BETA: signed beta (float). Defaults to DEFAULT_BETA.
* NSC_FORM: "signed" (main) or "exponential" (form control).
* NSC_SCOPE: "ffn" (main) or "joint" (scope control).

The ablation always uses beta = 0 over the same starter matrices, independent of
the environment, so it remains a clean mechanism ablation.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any

from .student_score import (
    DEFAULT_BETA,
    WEIGHT_FORMS,
    WEIGHT_SCOPES,
    ablation_config,
    score_config,
)


def _selected_float(name: str, default: float) -> float:
    """Read a finite float from an environment variable.

    Args:
        name: Environment variable name.
        default: Value returned if unset or blank.

    Returns:
        Parsed float or the default.

    Raises:
        ValueError: The variable is nonnumeric or nonfinite.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a finite float, got {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite float, got {raw!r}")
    return value


def _selected_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    """Read a supported string from an environment variable.

    Args:
        name: Environment variable name.
        default: Value returned if unset or blank.
        choices: Allowed normalized values.

    Returns:
        Lowercased, stripped selection or the default.

    Raises:
        ValueError: The normalized value is unsupported.
    """
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw not in choices:
        raise ValueError(f"{name} must be one of {choices}, got {raw!r}")
    return raw


def selected_beta() -> float:
    """Read the starter context strength from NSC_BETA.

    Returns:
        Finite signed beta, or DEFAULT_BETA when unset or blank.

    Raises:
        ValueError: NSC_BETA is present and invalid.
    """
    return _selected_float("NSC_BETA", DEFAULT_BETA)


def selected_form() -> str:
    """Read the starter weight family from NSC_FORM.

    Returns:
        "signed" or "exponential". Defaults to "signed".

    Raises:
        ValueError: NSC_FORM is present and unsupported.
    """
    return _selected_choice("NSC_FORM", "signed", WEIGHT_FORMS)


def selected_scope() -> str:
    """Read the starter weight scope from NSC_SCOPE.

    Returns:
        "ffn" or "joint". Defaults to "ffn".

    Raises:
        ValueError: NSC_SCOPE is present and unsupported.
    """
    return _selected_choice("NSC_SCOPE", "ffn", WEIGHT_SCOPES)


def score(config: Mapping[str, Any]) -> float:
    """Score an architecture through the course evaluator interface.

    Args:
        config: Starter mapping with d_model, n_layer, n_head, and d_inner.

    Returns:
        Stage 1 score using NSC_BETA, NSC_FORM, and NSC_SCOPE. Higher scores predict
        lower PPL.

    Raises:
        ValueError: The configuration or an environment setting is invalid.
    """
    return score_config(
        config,
        beta=selected_beta(),
        form=selected_form(),
        scope=selected_scope(),
    )


def ablation(config: Mapping[str, Any]) -> float:
    """Score the course additive NSC ablation.

    Args:
        config: Starter mapping with d_model, n_layer, n_head, and d_inner.

    Returns:
        Sum of A_l + F_l at beta = 0, independent of environment settings.

    Raises:
        ValueError: The configuration is invalid.
    """
    return ablation_config(config)
