#!/usr/bin/env python3
"""Reproduce the exploratory Stage 2 comparison without modifying Stage 1 outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "course/nsc-starter"))
import evaluate as evaluator  # noqa: E402

from cs5491_nsc import (  # noqa: E402
    layer_specs_from_config,
    scale_normalized_config,
    score_config,
)
from cs5491_nsc.student_score import depth_only_score, scale_only_score  # noqa: E402

SETTINGS = {
    "main(beta=-100)": {"beta": -100},
    "exponential(beta=-100)": {"beta": -100, "form": "exponential"},
    "joint(beta=-1)": {"beta": -1, "scope": "joint"},
}
STAGE2 = "Stage 2 (0 hyperparameters)"
NOTICE = (
    "Stage 2 的提出受此前 final 错例诊断启发，因此其 final 指标属于探索性验证"
    "（Exploratory Validation），而非独立盲测。\n\n"
    "Stage 2 was motivated by prior final-split error analysis. Its final metrics "
    "are exploratory validation, not an independent blind test."
)


def evaluate_split(split):
    """Evaluate all seven frozen methods on one course split.

    Use -valid_ppl on development and -test_ppl on final. Controlled pairs
    share d_model and satisfy min(total_i, total_j) / max(total_i, total_j)
    >= 0.90. Budget regret is the mean best selected PPL minus the pool minimum.

    Args:
        split: Archived split key, either "development" or "final".

    Returns:
        A mapping of architecture IDs, canonicalized scores, rank and budget
        statistics, and controlled main inversions with Stage 2 correction flags.

    Raises:
        ValueError: A budget pool contains fewer than k candidates.
    """
    data = ROOT / "course/nsc-starter/data"

    def read(name):
        """Read a course data JSON file by its stem.

        Args:
            name: Base name without the .json suffix.

        Returns:
            The decoded archive object.
        """
        return json.loads((data / f"{name}.json").read_text(encoding="utf-8"))

    configs, resources = read("architectures"), read("resources")
    keys, labels = read("splits")[split], read(f"{split}_labels")
    label = "valid_ppl" if split == "development" else "test_ppl"
    ppl = [labels[key][label] for key in keys]
    # Align the target with scores: higher quality means lower PPL.
    quality = [-v for v in ppl]
    totals = [resources[key]["total"] for key in keys]
    functions = {"baseline": evaluator.original_nsc}
    for name, kwargs in SETTINGS.items():
        functions[name] = lambda config, kwargs=kwargs: score_config(config, **kwargs)
    functions[STAGE2] = scale_normalized_config
    functions["Scale-only"] = lambda config: scale_only_score(
        layer_specs_from_config(config)
    )
    functions["Depth-only"] = lambda config: depth_only_score(
        layer_specs_from_config(config)
    )
    scores = {
        name: [evaluator.canonical(fn(configs[key])) for key in keys]
        for name, fn in functions.items()
    }
    pairs = [(i, j) for i in range(len(keys)) for j in range(i)]
    # Apply the starter size-control rule to unordered pairs.
    matched = [
        (i, j)
        for i, j in pairs
        if configs[keys[i]]["d_model"] == configs[keys[j]]["d_model"]
        and min(totals[i], totals[j]) / max(totals[i], totals[j]) >= 0.90
    ]
    ranking = {
        name: {
            "spearman_rho": evaluator.correlation(
                evaluator.ranks(values), evaluator.ranks(quality)
            ),
            "all_pairs": evaluator.pair_summary(values, quality, pairs),
            "size_controlled_pairs": evaluator.pair_summary(values, quality, matched),
        }
        for name, values in scores.items()
    }
    # Keep the starter budget pools and random seed schedule for tie-breaking.
    selection = []
    for budget in evaluator.BUDGETS:
        pool = [i for i, total in enumerate(totals) if total <= budget]
        for k in evaluator.K_VALUES:
            if len(pool) < k:
                raise ValueError(f"Insufficient candidates: {split}, {budget}, {k}")
            selection.append(
                {
                    "parameter_cap": budget,
                    "k": k,
                    "eligible": len(pool),
                    "oracle_ppl": min(ppl[i] for i in pool),
                    "methods": {
                        name: evaluator.select_trials(
                            pool, values, k, ppl, 202627 + budget + k
                        )
                        for name, values in scores.items()
                    },
                }
            )
    # A negative product identifies a strict inversion of the quality order.
    main = scores["main(beta=-100)"]
    failures = []
    for i, j in matched:
        if (main[i] - main[j]) * (quality[i] - quality[j]) < 0:
            failures.append(
                {
                    "ids": [keys[i], keys[j]],
                    "configs": [configs[keys[i]], configs[keys[j]]],
                    "ppl": [ppl[i], ppl[j]],
                    "total_parameters": [totals[i], totals[j]],
                    "main_scores": [main[i], main[j]],
                    "stage2_scores": [scores[STAGE2][i], scores[STAGE2][j]],
                    "stage2_corrected": (scores[STAGE2][i] - scores[STAGE2][j])
                    * (quality[i] - quality[j])
                    > 0,
                }
            )
    return {
        "label": label,
        "architectures": len(keys),
        "keys": keys,
        "scores": scores,
        "ranking": ranking,
        "selection": selection,
        "main_controlled_inversions": failures,
    }


def render(payload):
    """Format the fixed-split comparison for the report.

    Args:
        payload: Evaluation mapping containing "splits" and the output of
            evaluate_split for each split.

    Returns:
        Markdown text with correlation and absolute-regret tables and the
        exploratory validation notice.
    """
    lines = [
        "# Stage 2 comparison and ablations",
        "",
        "复现：`python scripts/stage2_comparison.py`。Stage 1 beta 固定取自 `docs/archive/selected-settings.md`，本脚本不调参。",
        "",
        "排序目标为负 PPL：dev 使用 valid_ppl，final 使用 test_ppl。受控配对：相同 d_model 且 min(total)/max(total) ≥ 0.90；并列前将分数规范化为 12 位有效数字。",
        "",
        "绝对遗憾 = 所选 Top-k 中最佳 PPL − 预算池最佳 PPL；预算使用存档 total 参数量（含嵌入）。200 次重复仅用于随机打破评分并列，种子 202627 + budget + k，并非训练种子不确定性。",
    ]
    for split, run in payload["splits"].items():
        n_pairs = run["ranking"]["baseline"]["size_controlled_pairs"]["pairs"]
        lines += [
            "",
            f"## {split} ({run['architectures']} architectures; {n_pairs} controlled pairs)",
            "",
            "| method | Spearman rho | Global Kendall tau_b | Controlled tau_b |",
            "|---|---:|---:|---:|",
        ]
        for name, row in run["ranking"].items():
            lines.append(
                f"| {name} | {row['spearman_rho']:.6f} | {row['all_pairs']['tau_b']:.6f} | {row['size_controlled_pairs']['tau_b']:.6f} |"
            )
        lines += [
            "",
            "| method | 10M Top-1 | 10M Top-3 | 20M Top-1 | 20M Top-3 | 30M Top-1 | 30M Top-3 | 50M Top-1 | 50M Top-3 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            "| candidates | "
            + " | ".join(str(cell["eligible"]) for cell in run["selection"])
            + " |",
        ]
        for name in run["ranking"]:
            lines.append(
                f"| {name} | "
                + " | ".join(
                    f"{cell['methods'][name]['mean_regret']:.4f}"
                    for cell in run["selection"]
                )
                + " |"
            )
        lines += ["", NOTICE]
    return "\n".join(lines) + "\n"


def main() -> None:
    """Write the Stage 2 JSON and Markdown comparison and print the Markdown.

    Writes both files to --output-dir (work/repro/stage2 by default) using fixed
    settings for both splits.
    The JSON records data and source hashes. The Stage 2 score is
    sum_l (A_l + F_l) / sqrt(l), using the matrix-local MP scale.

    Returns:
        None. The files and standard output carry the results.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "work/repro/stage2")
    args = parser.parse_args()
    data = ROOT / "course/nsc-starter/data"
    payload = {
        "meta": {
            "notice": NOTICE,
            "settings": SETTINGS,
            "stage2": "sum_l (A_l + F_l)/sqrt(l); s(m,n)=1/sqrt(max(m,n)); l starts at 1",
            "ablations": {
                "Scale-only": "matrix-local scale and additive aggregation",
                "Depth-only": "fixed s=0.02 and inverse square root depth weighting",
            },
            "command": "python scripts/stage2_comparison.py",
            "data_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(data.glob("*.json"))
            },
            "source_sha256": {
                str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (
                    Path(__file__),
                    ROOT / "src/cs5491_nsc/student_score.py",
                    ROOT / "course/nsc-starter/evaluate.py",
                )
            },
            "score_precision": "12 significant digits",
            "repeats": evaluator.REPEATS,
            "seed": "202627 + budget + k",
        },
        "splits": {split: evaluate_split(split) for split in ("development", "final")},
    }
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "stage2-comparison.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output / "stage2-comparison.md").write_text(render(payload), encoding="utf-8")
    print(render(payload))


if __name__ == "__main__":
    main()
