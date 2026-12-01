"""Frozen projection adapters and score-before-label evaluation for AutoFormer and HAT."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "course/nsc-starter"))

from evaluate import canonical, correlation, pair_summary, ranks  # noqa: E402

from cs5491_nsc import psi_mp, weighted_layer_score  # noqa: E402

METHODS = (
    "Original NSC",
    "Main (-100)",
    "Exponential (-100)",
    "Joint (-1)",
    "Stage 2 SNDA",
    "Scale-only",
    "Depth-only",
)
FROZEN_FILES = (
    "validation/preregistration.md",
    "validation/benchmark.py",
    "src/cs5491_nsc/student_score.py",
    "src/cs5491_nsc/nsc_utils.py",
    "src/cs5491_nsc/__init__.py",
    "course/nsc-starter/evaluate.py",
)


def positive_int(value):
    """Validate a required positive integer dimension or count."""
    if type(value) is not int or value <= 0:
        raise ValueError(f"Expected a positive integer, got {value!r}")
    return value


def attention(query, memory, qkv, heads):
    """Return Q/K/V matrices per head and the whole output projection."""
    for size in (query, memory, qkv, heads):
        positive_int(size)
    width, remainder = divmod(qkv, heads)
    if remainder:
        raise ValueError("QKV width must divide exactly into heads")
    return [(query, width, heads), (memory, width, 2 * heads), (qkv, query, 1)]


def layered(values, depth):
    """Select active layers only, rejecting missing layer-level fields."""
    if not isinstance(values, list) or len(values) < depth:
        raise ValueError("Missing sampled layer fields")
    return values[:depth]


def autoformer(config):
    """Map the upstream --change_qk path with uniform embedding width."""
    depth = positive_int(config["layer_num"])
    embed = config["embed_dim"]
    if isinstance(embed, list):
        widths = layered(embed, depth)
        if len(set(widths)) != 1:
            raise ValueError("AutoFormer requires a uniform residual width")
        embed = widths[0]
    embed = positive_int(embed)
    heads = layered(config["num_heads"], depth)
    ratios = layered(config["mlp_ratio"], depth)
    stack = []
    for count, ratio in zip(heads, ratios):
        count = positive_int(count)
        if type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("Invalid AutoFormer MLP ratio")
        ffn = positive_int(int(embed * ratio))
        stack.append((embed, ffn, attention(embed, embed, 64 * count, count)))
    return (embed,), [stack]


def hat(config):
    """Map HAT self/cross projections using the official run's QKV dimension."""
    encoder, decoder = config["encoder"], config["decoder"]
    enc = positive_int(encoder["encoder_embed_dim"])
    dec = positive_int(decoder["decoder_embed_dim"])
    qkv = positive_int(config["qkv_dim"])
    stacks = []
    for name, spec, width in (("encoder", encoder, enc), ("decoder", decoder, dec)):
        depth = positive_int(spec[f"{name}_layer_num"])
        ffns = layered(spec[f"{name}_ffn_embed_dim"], depth)
        heads = layered(spec[f"{name}_self_attention_heads"], depth)
        stack = []
        for i, (ffn, count) in enumerate(zip(ffns, heads)):
            projections = attention(width, width, qkv, count)
            if name == "decoder":
                cross = layered(spec["decoder_ende_attention_heads"], depth)[i]
                choices = layered(spec["decoder_arbitrary_ende_attn"], depth)
                if type(choices[i]) is not int or choices[i] not in (-1, 1, 2):
                    raise ValueError("Unsupported HAT cross-attention group")
                if choices[i] >= positive_int(encoder["encoder_layer_num"]):
                    raise ValueError("Cross-attention requests inactive encoder layers")
                # The upstream implementation concatenates memory along sequence length.
                projections += attention(dec, enc, qkv, cross)
            stack.append((width, positive_int(ffn), projections))
        stacks.append(stack)
    return (enc, dec), stacks


def score_stacks(stacks):
    """Apply all seven fixed scorers, resetting depth and load per stack."""
    scores = dict.fromkeys(METHODS, 0.0)
    std = 0.02

    def critical(m, n):
        return psi_mp(m, n, 1 / math.sqrt(max(m, n)))

    for stack in stacks:
        fixed_a, fixed_f, loads = [], [], []
        for depth, (width, ffn, attention_shapes) in enumerate(stack, 1):
            fixed_a.append(
                sum(count * psi_mp(m, n, std) for m, n, count in attention_shapes)
            )
            fixed_f.append(2 * psi_mp(width, ffn, std))
            loads.append(0.5 * width * ffn * std**4)
            local = sum(count * critical(m, n) for m, n, count in attention_shapes)
            local += 2 * critical(width, ffn)
            scores["Stage 2 SNDA"] += local / math.sqrt(depth)
            scores["Scale-only"] += local
            scores["Depth-only"] += (fixed_a[-1] + fixed_f[-1]) / math.sqrt(depth)
        for name, beta, form, scope in (
            ("Original NSC", 0, "signed", "ffn"),
            ("Main (-100)", -100, "signed", "ffn"),
            ("Exponential (-100)", -100, "exponential", "ffn"),
            ("Joint (-1)", -1, "signed", "joint"),
        ):
            scores[name] += weighted_layer_score(
                fixed_a, fixed_f, loads, beta=beta, form=form, scope=scope
            )
    return {method: canonical(value) for method, value in scores.items()}


def digest(payload):
    """Return a canonical JSON SHA-256 for config/label joins."""
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def git(*args):
    """Read provenance only from the local Git repository."""
    return subprocess.check_output(["git", *args], cwd=ROOT)


def verify_commit(commit):
    """Require a real frozen commit and exact working-copy scorer bytes."""
    actual = git("rev-parse", "--verify", f"{commit}^{{commit}}").decode().strip()
    for file in FROZEN_FILES:
        if git("show", f"{actual}:{file}") != (ROOT / file).read_bytes():
            raise ValueError(f"Frozen file differs from {actual}: {file}")
    return actual


def score_manifest(benchmark, manifest, commit):
    """Score a metadata-only manifest and retain IDs, shapes and provenance."""
    commit = verify_commit(commit)
    mapping = autoformer if benchmark == "autoformer" else hat
    candidates = json.loads(manifest.read_text(encoding="utf-8"))
    ids, configs = set(), set()
    entries = []
    required = {"id", "cohort", "parameters", "config", "source"}
    for row in candidates:
        if not isinstance(row, dict) or row.keys() != required:
            raise ValueError("Manifest must contain only the five preregistered fields")
        if any(
            not isinstance(row[k], str) or not row[k].strip()
            for k in ("id", "cohort", "source")
        ):
            raise ValueError("Missing candidate ID, cohort or source")
        signature = digest(row["config"])
        # Keep repeated architectures separate only when their evaluation settings differ.
        key = (row["cohort"], signature)
        if row["id"] in ids or key in configs:
            raise ValueError("Candidate IDs and cohort/config tuples must be unique")
        ids.add(row["id"])
        configs.add(key)
        widths, stacks = mapping(row["config"])
        entries.append(
            {
                "id": row["id"],
                "cohort": row["cohort"],
                "source": row["source"],
                "parameters": positive_int(row["parameters"]),
                "widths": widths,
                "config_sha256": signature,
                "scores": score_stacks(stacks),
            }
        )
    if len(entries) < 2:
        raise ValueError("At least two real aligned candidates are required")
    return {
        "benchmark": benchmark,
        "commit": commit,
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "entries": entries,
    }


def evaluate(sealed, labels, seal_digest, source, output):
    """Join frozen scores to audited official labels, then write rows and metrics."""
    raw = sealed.read_bytes()
    if hashlib.sha256(raw).hexdigest() != seal_digest:
        raise ValueError("Sealed-score SHA-256 mismatch")
    payload = json.loads(raw)
    verify_commit(payload["commit"])
    rows = payload["entries"]
    measured = json.loads(labels.read_text(encoding="utf-8"))
    by_id = {row["id"]: row for row in measured}
    if len(by_id) != len(measured) or by_id.keys() != {r["id"] for r in rows}:
        raise ValueError("The label file must match the frozen ID set exactly")
    quality = []
    for row in rows:
        label = by_id[row["id"]]
        if label["config_sha256"] != row["config_sha256"]:
            raise ValueError(f"Configuration/label mismatch: {row['id']}")
        value = label["quality"]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or not 0 <= value <= 100
        ):
            raise ValueError(f"Invalid accuracy percentage or BLEU: {row['id']}")
        quality.append(value)
    pairs = [(i, j) for i in range(len(rows)) for j in range(i)]
    controlled = [
        (i, j)
        for i, j in pairs
        if rows[i]["cohort"] == rows[j]["cohort"]
        and rows[i]["widths"] == rows[j]["widths"]
        and min(rows[i]["parameters"], rows[j]["parameters"]) * 10
        >= max(rows[i]["parameters"], rows[j]["parameters"]) * 9
    ]
    metrics = {}
    for method in METHODS:
        values = [row["scores"][method] for row in rows]
        metrics[method] = {
            "spearman_rho": correlation(ranks(values), ranks(quality)),
            "global": pair_summary(values, quality, pairs),
            "controlled": pair_summary(values, quality, controlled),
        }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("id", "cohort", "parameters", "config_sha256", "quality", *METHODS)
        )
        for row, value in zip(rows, quality):
            writer.writerow(
                [
                    *(row[k] for k in ("id", "cohort", "parameters", "config_sha256")),
                    value,
                    *(row["scores"][m] for m in METHODS),
                ]
            )
    summary = {
        "benchmark": payload["benchmark"],
        "commit": payload["commit"],
        "manifest_sha256": payload["manifest_sha256"],
        "score_sha256": seal_digest,
        "labels_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
        "label_source": source,
        "architectures": len(rows),
        "metrics": metrics,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (output / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            (
                "method",
                "spearman_rho",
                "global_tau_b",
                "controlled_tau_b",
                "controlled_pairs",
            )
        )
        for method, entry in metrics.items():
            writer.writerow(
                (
                    method,
                    entry["spearman_rho"],
                    entry["global"]["tau_b"],
                    entry["controlled"]["tau_b"],
                    entry["controlled"]["pairs"],
                )
            )


def main():
    """Run the pre-label or post-label stage as separate commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    score = modes.add_parser("score")
    score.add_argument("benchmark", choices=("autoformer", "hat"))
    score.add_argument("manifest", type=Path)
    score.add_argument("--commit", required=True)
    score.add_argument("--output", type=Path, required=True)
    results = modes.add_parser("evaluate")
    results.add_argument("sealed", type=Path)
    results.add_argument("labels", type=Path)
    results.add_argument("--score-sha256", required=True)
    results.add_argument("--label-source", required=True)
    results.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "score":
        payload = score_manifest(args.benchmark, args.manifest, args.commit)
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        print(hashlib.sha256(args.output.read_bytes()).hexdigest())
    else:
        evaluate(
            args.sealed,
            args.labels,
            args.score_sha256,
            args.label_source,
            args.output_dir,
        )


if __name__ == "__main__":
    main()
