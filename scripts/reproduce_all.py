#!/usr/bin/env python3
"""Run the complete report reproduction on the archived course benchmark.

Run with the Python interpreter used to install requirements.txt. Generated
results go to work/repro/ under the repository root.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "work" / "repro"
SWEEP = OUTPUT / "beta-sweep"
STAGE1 = OUTPUT / "stage1-dev"
STAGE2 = OUTPUT / "stage2"
COMPARISON = STAGE2 / "stage2-comparison.json"
FIGURE = STAGE1 / "fig1-rho-vs-beta.png"


def print_summary(elapsed: float) -> None:
    """Print timings, fresh comparison metrics, and artifact paths.

    Args:
        elapsed: Elapsed wall-clock seconds for the pipeline.

    Raises:
        OSError: An expected output is missing or unreadable.
        ValueError: The comparison JSON or its final 50M Top-1 cell is invalid.
        KeyError: A required ranking or budget field is missing.
    """
    outputs = [
        *(SWEEP / f"beta_sweep.{suffix}" for suffix in ("csv", "md", "json")),
        *(
            STAGE1 / name
            for name in (
                "ranking.md",
                "budget.md",
                "tables.json",
                "beta-curve.csv",
                "README.md",
            )
        ),
        FIGURE,
        COMPARISON.with_suffix(".md"),
        COMPARISON,
    ]
    for path in outputs:
        if not path.is_file() or path.stat().st_size == 0:
            raise OSError(f"missing or empty output: {path.relative_to(ROOT)}")

    splits = json.loads(COMPARISON.read_text(encoding="utf-8"))["splits"]
    final_50m = next(
        (
            cell
            for cell in splits["final"]["selection"]
            if cell["parameter_cap"] == 50_000_000 and cell["k"] == 1
        ),
        None,
    )
    if final_50m is None:
        raise ValueError("missing final 50M Top-1 results")

    lines = [
        f"Reproduction complete in {elapsed:.2f} s (Python {sys.version.split()[0]}).",
        "Method         Split   Spearman rho  Controlled tau_b  50M Top-1 regret (PPL)",
    ]
    for label, method in (
        ("Stage 1 main", "main(beta=-100)"),
        ("Stage 2 SNDA", "Stage 2 (0 hyperparameters)"),
    ):
        for split in ("development", "final"):
            row = splits[split]["ranking"][method]
            rho = row["spearman_rho"]
            tau = row["size_controlled_pairs"]["tau_b"]
            regret = (
                f"{final_50m['methods'][method]['mean_regret']:.4f}"
                if split == "final"
                else "-"
            )
            split_label = "dev" if split == "development" else "final"
            lines.append(
                f"{label:14s} {split_label:7s} {rho:12.6f} {tau:17.6f}  {regret}"
            )

    lines.append("Generated files (relative to the repository root):")
    lines.extend(f"  {path.relative_to(ROOT).as_posix()}" for path in outputs)
    print("\n".join(lines))


def main() -> int:
    """Run each child with the current Python and return 0 on success or 1 on failure."""
    started = time.perf_counter()
    env = os.environ.copy()
    # The verifiers expect the default signed FFN adapter. The sweep sets its own grid.
    for key in ("NSC_BETA", "NSC_FORM", "NSC_SCOPE"):
        env.pop(key, None)
    # Keep plotting headless with a writable cache, including on fresh machines.
    env["MPLCONFIGDIR"] = str(OUTPUT / ".matplotlib")

    steps = (
        ("Unit tests", ("-m", "pytest")),
        ("Course starter self-check", ("course/nsc-starter/check_starter.py",)),
        ("Stage 1 baseline verification", ("scripts/verify_baseline.py", "--no-write")),
        ("Stage 1 adapter verification", ("scripts/verify_adapter.py",)),
        ("Stage 1 FFN reorder example", ("-m", "examples.reorder_demo")),
        ("Stage 1 beta sweep", ("scripts/sweep_beta.py", "--output-dir", SWEEP)),
        (
            "Stage 1 development tables",
            (
                "scripts/build_tables.py",
                "--output-dir",
                STAGE1,
                "--sweep-csv",
                SWEEP / "beta_sweep.csv",
            ),
        ),
        (
            "Stage 1 Figure 1",
            (
                "scripts/make_figures.py",
                "--curve",
                STAGE1 / "beta-curve.csv",
                "--output",
                FIGURE,
            ),
        ),
        (
            "Stage 2 comparison",
            ("scripts/stage2_comparison.py", "--output-dir", STAGE2),
        ),
        (
            "AutoFormer synthetic check",
            ("scripts/eval_autoformer_stub.py", "--dry-run"),
        ),
    )
    for index, (label, args) in enumerate(steps, start=1):
        print(f"\n[{index}/{len(steps)}] {label}", flush=True)
        try:
            subprocess.run(
                [sys.executable, "-X", "utf8", *args], cwd=ROOT, env=env, check=True
            )
        except subprocess.CalledProcessError as exc:
            print(
                f"FAILED: {label} exited with status {exc.returncode}. "
                "See the preceding output.",
                file=sys.stderr,
            )
            return 1
        except OSError as exc:
            print(f"FAILED: could not start {label}: {exc}", file=sys.stderr)
            return 1

    try:
        print_summary(time.perf_counter() - started)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(
            f"FAILED: could not summarize reproduction outputs: {exc}", file=sys.stderr
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
