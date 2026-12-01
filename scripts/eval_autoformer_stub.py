#!/usr/bin/env python3
"""Score synthetic AutoFormer subnets with the frozen Stage 2 matrix mapping."""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Mapping, Sequence
from numbers import Real
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cs5491_nsc import psi_mp  # noqa: E402

# AutoFormer with --change_qk uses H * 64 attention channels.
HEAD_DIM = 64


def _positive_int(value: object, field: str) -> int:
    """Validate a structural integer without accepting bool.

    Args:
        value: Candidate dimension or count.
        field: Name used in validation errors.

    Returns:
        The positive integer.

    Raises:
        ValueError: The input is not a positive integer or is a bool.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return value


def _layer_values(value: object, depth: int, field: str) -> Sequence:
    """Check the length of a per-layer config sequence.

    Args:
        value: Expected list or tuple.
        depth: Required number of layers.
        field: Name used in validation errors.

    Returns:
        The original sequence with depth entries.

    Raises:
        ValueError: The input is not a list or tuple of the requested length.
    """
    if not isinstance(value, (list, tuple)) or len(value) != depth:
        raise ValueError(f"{field} must be a list or tuple with {depth} entries")
    return value


def _critical_capacity(m: int, n: int) -> float:
    """Score one matrix at the critical MP scale.

    Args:
        m: Positive matrix dimension.
        n: Positive matrix dimension.

    Returns:
        psi_mp(m, n, 1 / sqrt(max(m, n))).
    """
    return psi_mp(m, n, 1.0 / math.sqrt(max(m, n)))


def score_autoformer_subnet(subnet_cfg: Mapping) -> float:
    """Score a sampled AutoFormer using the --change_qk mapping.

    For width d, head count H, and f = int(d * mlp_ratio), split Q/K/V into
    3H matrices of shape (d, 64) and use the full output projection (64H, d).
    The two MLP projections contribute 2 * psi(d, f). Each matrix uses
    s_crit(m, n) = 1 / sqrt(max(m, n)).

    Args:
        subnet_cfg: Mapping with depth (or layer_num), positive embed_dim (one
            integer or the same value repeated per layer), and depth-length
            num_heads and mlp_ratio sequences. Head counts are positive integers,
            and ratios are positive finite reals.

    Returns:
        Sum over one-based layers of (A_l + F_l) / sqrt(l) using the critical MP
        scale for each matrix.

    Raises:
        ValueError: Dimensions, layer lists or ratios are invalid or the result is
            nonfinite.
    """
    depth = _positive_int(subnet_cfg.get("depth", subnet_cfg.get("layer_num")), "depth")
    if (
        "layer_num" in subnet_cfg
        and _positive_int(subnet_cfg["layer_num"], "layer_num") != depth
    ):
        raise ValueError("depth and layer_num must agree")

    embed_dim = subnet_cfg.get("embed_dim")
    if isinstance(embed_dim, (list, tuple)):
        widths = [
            _positive_int(width, "embed_dim")
            for width in _layer_values(embed_dim, depth, "embed_dim")
        ]
        if any(width != widths[0] for width in widths):
            raise ValueError("AutoFormer requires uniform residual embedding width")
        embed_dim = widths[0]
    width = _positive_int(embed_dim, "embed_dim")
    heads = _layer_values(subnet_cfg.get("num_heads"), depth, "num_heads")
    ratios = _layer_values(subnet_cfg.get("mlp_ratio"), depth, "mlp_ratio")

    total = 0.0
    for layer, (head_count, ratio) in enumerate(zip(heads, ratios), start=1):
        h = _positive_int(head_count, "num_heads")
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, Real)
            or not math.isfinite(ratio)
            or ratio <= 0
        ):
            raise ValueError("mlp_ratio must contain finite positive numbers")
        if not math.isfinite(width * ratio) or width * ratio < 1:
            raise ValueError("mlp_ratio must yield a finite positive hidden width")
        # Match AutoFormer: truncate the positive MLP width to an integer.
        inner = int(width * ratio)
        attention = 3 * h * _critical_capacity(width, HEAD_DIM)
        # The output projection consumes all concatenated heads.
        attention += _critical_capacity(h * HEAD_DIM, width)
        mlp = 2 * _critical_capacity(width, inner)
        total += (attention + mlp) / math.sqrt(layer)
    if not math.isfinite(total):
        raise ValueError("score must be finite")
    return float(total)


def dry_run() -> None:
    """Score three synthetic subnets and print their expected order.

    Returns:
        None. Scores and the order check are printed to standard output.

    Raises:
        RuntimeError: The scores violate the expected nonnegative strict ordering.
    """
    common = {"embed_dim": 192, "depth": 2, "num_heads": [3, 4]}
    subnets = {
        "wide-first": {**common, "mlp_ratio": [4.0, 2.0]},
        "narrow-first": {**common, "mlp_ratio": [2.0, 4.0]},
        "uniform-narrow": {**common, "mlp_ratio": [2.0, 2.0]},
    }
    scores = {name: score_autoformer_subnet(cfg) for name, cfg in subnets.items()}
    order = sorted(scores, key=scores.__getitem__, reverse=True)
    if not (
        scores["wide-first"] > scores["narrow-first"] > scores["uniform-narrow"] >= 0
    ):
        raise RuntimeError(f"Unexpected synthetic scores: {scores}")
    for name in order:
        print(f"{name:16s} {scores[name]:.9f}")
    print("PASS: " + " > ".join(order))


def main() -> None:
    """Run the offline synthetic check when --dry-run is supplied.

    Returns:
        None. The check prints its result to standard output.

    Raises:
        SystemExit: The command line lacks --dry-run or is invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="run the three synthetic subnets"
    )
    args = parser.parse_args()
    if not args.dry_run:
        parser.error("use --dry-run to run the synthetic self-check")
    dry_run()


if __name__ == "__main__":
    main()
