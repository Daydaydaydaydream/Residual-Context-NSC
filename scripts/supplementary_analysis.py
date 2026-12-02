#!/usr/bin/env python3
"""Frozen-setting architecture bootstrap and embedding-stratified diagnostics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "course/nsc-starter"))
import evaluate as evaluator  # noqa: E402

from cs5491_nsc import score_config  # noqa: E402

FIELDS = (
    "adaptive",
    "n_token",
    "d_embed",
    "d_model",
    "div_val",
    "cutoffs",
    "tie_weight",
    "tie_projs",
)
SETTINGS = {
    "main": ("signed", "ffn", -100),
    "joint": ("signed", "joint", -1),
    "exponential": ("exponential", "ffn", -100),
}
METRICS = ("spearman_rho", "tau_b", "controlled_tau_b")


def tau_weighted(x, y, pairs, counts):
    """Each distinct original-ID pair gets multiplicity count[i]*count[j]."""
    i, j = pairs
    weights = counts[i] * counts[j]
    dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
    denom = np.sqrt(
        float(np.sum(weights * (dx != 0))) * float(np.sum(weights * (dy != 0)))
    )
    return float(np.sum(weights * dx * dy) / denom) if denom else None


def metrics(scores, quality, pairs, matched, counts):
    indices = np.repeat(np.arange(len(counts)), counts)
    x, y = rankdata(scores[indices]), rankdata(quality[indices])
    x, y = x - x.mean(), y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return [
        float(x @ y / denom) if denom else None,
        tau_weighted(scores, quality, pairs, counts),
        tau_weighted(scores, quality, matched, counts),
    ]


def interval(values, point):
    valid = [v for v in values if v is not None]
    return {
        "estimate": point,
        "ci95": np.percentile(valid, [2.5, 97.5]).tolist() if valid else None,
        "valid_replicates": len(valid),
        "undefined_replicates": len(values) - len(valid),
        "undefined_fraction": 1 - len(valid) / len(values),
    }


def bootstrap(scores, quality, widths, totals, repeats, seed):
    n = len(quality)
    pairs = np.triu_indices(n, 1)
    i, j = pairs
    mask = (widths[i] == widths[j]) & (
        np.minimum(totals[i], totals[j]) / np.maximum(totals[i], totals[j]) >= 0.90
    )
    matched = (i[mask], j[mask])
    strata = [np.flatnonzero(widths == width) for width in np.unique(widths)]
    rng = np.random.default_rng(seed)
    point = {
        name: metrics(s, quality, pairs, matched, np.ones(n, dtype=int))
        for name, s in scores.items()
    }
    draws = {name: [] for name in scores}
    for _ in range(repeats):
        sampled = np.concatenate(
            [rng.choice(ids, len(ids), replace=True) for ids in strata]
        )
        counts = np.bincount(sampled, minlength=n)
        for name, s in scores.items():
            draws[name].append(metrics(s, quality, pairs, matched, counts))
    result = {}
    for name in scores:
        result[name] = {}
        for m, metric in enumerate(METRICS):
            delta = [
                a[m] - b[m] if a[m] is not None and b[m] is not None else None
                for a, b in zip(draws[name], draws["original_nsc"])
            ]
            p = point[name][m]
            b = point["original_nsc"][m]
            result[name][metric] = interval([row[m] for row in draws[name]], p)
            result[name][metric]["delta_vs_nsc"] = interval(
                delta, p - b if p is not None and b is not None else None
            )
    return {
        "matched_pairs": len(matched[0]),
        "strata": {str(w): int(sum(widths == w)) for w in np.unique(widths)},
        "methods": result,
    }


def embedding_groups(keys, configs, resources, scores, ppl):
    groups = {}
    for i, key in enumerate(keys):
        signature = json.dumps({f: configs[key][f] for f in FIELDS}, sort_keys=True)
        groups.setdefault(signature, []).append(i)
    rows = []
    for number, (signature, ids) in enumerate(sorted(groups.items()), 1):
        for cap in evaluator.BUDGETS:
            pool = [i for i in ids if resources[keys[i]]["total"] <= cap]
            fractions = [
                resources[keys[i]]["AdaEmb"] / resources[keys[i]]["total"] for i in pool
            ]
            ranking = {}
            if len(pool) >= 10:
                for name, s in scores.items():
                    ranking[name] = {
                        "rho": evaluator.correlation(
                            evaluator.ranks([s[i] for i in pool]),
                            evaluator.ranks([-ppl[i] for i in pool]),
                        ),
                        "tau_b": evaluator.pair_summary(
                            s.tolist(),
                            (-ppl).tolist(),
                            [(i, j) for a, i in enumerate(pool) for j in pool[:a]],
                        )["tau_b"],
                    }
            selection = []
            for k in evaluator.K_VALUES:
                cell = {
                    "k": k,
                    "status": "descriptive" if len(pool) >= k else "not_evaluable",
                    "methods": {},
                }
                if len(pool) >= k:
                    for name, s in {**scores, "random": None}.items():
                        stat = evaluator.select_trials(
                            pool, s, k, ppl, 202627 + cap + k
                        )
                        stat["relative_regret"] = stat["mean_regret"] / min(
                            ppl[i] for i in pool
                        )
                        cell["methods"][name] = stat
                selection.append(cell)
            rows.append(
                {
                    "group": f"G{number:02}",
                    "signature": json.loads(signature),
                    "group_n": len(ids),
                    "parameter_cap": cap,
                    "n": len(pool),
                    "ids": [keys[i] for i in pool],
                    "embedding_fraction": dict(
                        zip(
                            ("min", "median", "max"),
                            map(
                                float,
                                (min(fractions), np.median(fractions), max(fractions)),
                            ),
                        )
                    )
                    if fractions
                    else None,
                    "ranking_status": "descriptive_only_n_lt_10"
                    if len(pool) < 10
                    else "within_group_comparison",
                    "ranking": ranking,
                    "selection": selection,
                }
            )
    return rows


def fmt(v):
    return "NA" if v is None else f"{v:.6f}"


def git_head() -> str:
    """Return the current Git commit hash, or 'unavailable' outside a Git checkout."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results/supplementary"
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    data = ROOT / "course/nsc-starter/data"

    def read(name):
        return json.loads((data / (name + ".json")).read_text(encoding="utf-8"))

    configs, resources, splits = (
        read("architectures"),
        read("resources"),
        read("splits"),
    )
    payload = {
        "meta": {
            "seed": args.seed,
            "repeats": args.repeats,
            "settings": SETTINGS,
            "source_commit": git_head(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "data_sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(data.glob("*.json"))
            },
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "command": f"python scripts/supplementary_analysis.py --repeats {args.repeats} --seed {args.seed}",
            "note": "Post-final supplementary analysis; frozen settings, no retuning. Percentile intervals conditional on chosen settings; not training-seed uncertainty or causal evidence.",
        },
        "splits": {},
    }
    lines = [
        "# 架构 bootstrap（95% 百分位区间）",
        "",
        "按隐藏宽度分层抽取架构，各方法共享抽样；同 ID 自配对排除。差值区间直接来自同次抽样差值。",
        "",
        "| split | method | metric | estimate | 95% CI | delta vs NSC | delta 95% CI | undefined |",
        "|---|---|---|---:|---|---:|---|---:|",
    ]
    group_lines = [
        "# 嵌入配置分组诊断",
        "",
        "完整签名、架构 ID、所有方法的组内比较和预算选择见 analysis.json。n<10 不计算排序相关性；选择结果仅作描述，候选不足 k 标记不可评估。所有组和四档预算均披露。",
        "",
        "| split | group | group n | budget | n | AdaEmb/total min–median–max | ranking |",
        "|---|---|---:|---:|---:|---|---|",
    ]
    for split in ("development", "final"):
        keys = splits[split]
        labels = read(split + "_labels")
        label = "valid_ppl" if split == "development" else "test_ppl"
        ppl = np.array([labels[k][label] for k in keys])
        totals = np.array([resources[k]["total"] for k in keys])
        widths = np.array([configs[k]["d_model"] for k in keys])
        scores = {
            "original_nsc": np.array(
                [evaluator.canonical(evaluator.original_nsc(configs[k])) for k in keys]
            ),
            "position_example": np.array(
                [
                    evaluator.canonical(evaluator.position_example(configs[k]))
                    for k in keys
                ]
            ),
            "reported_parameters": totals,
            "reference_flops": np.array(
                [
                    evaluator.resource_estimate(configs[k])["reference_flops_per_token"]
                    for k in keys
                ]
            ),
        }
        scores["ablation"] = np.array(
            [evaluator.canonical(score_config(configs[k], beta=0)) for k in keys]
        )
        for name, (form, scope, beta) in SETTINGS.items():
            scores[name] = np.array(
                [
                    evaluator.canonical(
                        score_config(configs[k], beta=beta, form=form, scope=scope)
                    )
                    for k in keys
                ]
            )
        boot = bootstrap(scores, -ppl, widths, totals, args.repeats, args.seed)
        groups = embedding_groups(keys, configs, resources, scores, ppl)
        payload["splits"][split] = {
            "label": label,
            "keys": keys,
            "bootstrap": boot,
            "embedding_groups": groups,
        }
        for name, stats in boot["methods"].items():
            for metric, stat in stats.items():

                def ci(x):
                    return "NA" if x is None else "[" + ", ".join(map(fmt, x)) + "]"

                delta = stat["delta_vs_nsc"]
                lines.append(
                    f"| {split} | {name} | {metric} | {fmt(stat['estimate'])} | {ci(stat['ci95'])} | {fmt(delta['estimate'])} | {ci(delta['ci95'])} | {stat['undefined_replicates']}/{args.repeats} |"
                )
        for row in groups:
            f = row["embedding_fraction"]
            fraction = "NA" if f is None else " / ".join(f"{v:.1%}" for v in f.values())
            group_lines.append(
                f"| {split} | {row['group']} | {row['group_n']} | {row['parameter_cap'] // 1000000}M | {row['n']} | {fraction} | {row['ranking_status']} |"
            )
        print(split, "completed", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "analysis.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "bootstrap.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    (args.output_dir / "embedding-groups.md").write_text(
        "\n".join(group_lines) + "\n", encoding="utf-8"
    )
    # Flat, complete export for reviewing even non-evaluable group/budget cells.
    with (args.output_dir / "embedding-selection.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        fields = [
            "split",
            "group",
            "signature",
            "budget",
            "n",
            "k",
            "status",
            "method",
            "mean_best_ppl",
            "mean_regret",
            "relative_regret",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for split, result in payload["splits"].items():
            for row in result["embedding_groups"]:
                for cell in row["selection"]:
                    for method, stat in (cell["methods"] or {"": {}}).items():
                        writer.writerow(
                            {
                                "split": split,
                                "group": row["group"],
                                "signature": json.dumps(
                                    row["signature"], sort_keys=True
                                ),
                                "budget": row["parameter_cap"],
                                "n": row["n"],
                                "k": cell["k"],
                                "status": cell["status"],
                                "method": method,
                                **{key: stat.get(key) for key in fields[-3:]},
                            }
                        )


if __name__ == "__main__":
    main()
