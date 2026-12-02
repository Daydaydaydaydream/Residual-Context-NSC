# Residual-Context NSC

[Final report PDF](docs/final-report-with-stage2.pdf)

## Quick Start for TAs / One-Command Reproduction

1. Use **Python 3.11** and install `requirements.txt` in a virtual environment as shown below.
2. From the repository root, run `python scripts/reproduce_all.py`.
3. Check for **165 passed**, a passing AutoFormer synthetic check, and the metrics below. The runner stops on the first failure and lists all generated files on success.

| Method | Split | Spearman ρ | Controlled Kendall τ_b | 50M Top-1 regret (PPL) |
|---|---|---:|---:|---:|
| Stage 1 Main | Development | 0.9728 | 0.6667 | — |
| Stage 1 Main | Final | 0.9734 | 0.3730 | 2.5887 |
| Stage 2 SNDA | Development | 0.9753 | 0.6333 | — |
| Stage 2 SNDA | Final | 0.9780 | 0.3946 | 1.3291 |

The end-to-end benchmark run took **11.32 seconds** with a warm Matplotlib cache on macOS arm64 (Python 3.11.15). A previous cold-cache run took **19.92 seconds**. Both timings exclude dependency installation. The runner uses the checked-in benchmark, runs on CPU, and works offline after installation. The WikiText-2 training and report compilation are separate workflows below.

## Project Overview & Repository Structure

This CS5491 project evaluates layer-order and scale-aware extensions to Neural Spectral Capacity (NSC) for ranking Transformer architectures and selecting candidates under parameter budgets. Stage 1 weights feed-forward contributions using preceding FFN load. Stage 2 (SNDA) combines per-matrix spectral scale normalization with an inverse-square-root depth weight. Separate ablations isolate scale and depth, and a paired WikiText-2 study measures the effect of changing FFN ordering at a fixed model size.

| Path | Contents |
|---|---|
| [`src/cs5491_nsc/`](src/cs5491_nsc/) | Scorers, spectral-capacity utilities, and evaluator adapter |
| [`course/nsc-starter/`](course/nsc-starter/) | Course evaluator, starter checks, and 100 development + 100 final configurations and labels |
| [`scripts/`](scripts/) | Benchmark runner, adapter wrapper, evaluation, figures, and document builder |
| [`examples/reorder_demo.py`](examples/reorder_demo.py) | Controlled two-layer example |
| [`experiments/`](experiments/) | WikiText-2 training, proxy rankings, and the original Kaggle notebook |
| [`validation/`](validation/) | Preregistration, Git bundle, external evaluator, and protocol notes |
| [`results/`](results/) | Archived benchmark tables, [Stage 2 ablations](results/ablations/), and the [Kaggle results](results/causal/causal_ffn_results.json) |
| [`docs/`](docs/) | [Final submission PDF](docs/final-report-with-stage2.pdf), proposal, method notes, and historical milestones |
| [`report/`](report/) | LaTeX source and vector Figure 1 |
| [`tests/`](tests/) | Core scoring, adapter, and analysis tests |

## Environment Setup

Use Python 3.11 to reproduce the benchmark environment. The core package declares Python 3.9+ in `pyproject.toml`. Dependencies for the benchmark and tests are installed with `requirements.txt` (NumPy, SciPy, Matplotlib, pytest, and the local package). The measured setup used NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2, and pytest 9.0.3.

Linux / macOS:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If script activation is restricted, use `.\.venv\Scripts\python.exe` in place of `python`. Run commands from the repository root unless a command changes directory. Code blocks using `cd`, `export`, or heredocs assume a POSIX shell such as Bash or zsh.

PyTorch and Hugging Face `datasets` are only required for the causal runner. Install them as shown in that section. If the Hugging Face endpoint is slow, set `export HF_ENDPOINT=https://hf-mirror.com` in your shell (`$env:HF_ENDPOINT = 'https://hf-mirror.com'` in PowerShell). This setting is only needed for dataset downloads.

## Reproducing Benchmark & Ablation Results (LiteTransformerSearch)

```sh
python scripts/reproduce_all.py
```

The development grid searches signed FFN (Main), exponential FFN, and signed joint weights over β = 0, ±0.1, ±1, ±10, ±100, ±1000, using development Spearman ρ. Final evaluation uses the frozen settings Main −100, Exponential −100, and Joint −1. SNDA, Scale-only, and Depth-only use fixed formulas. Their comparison includes both splits, global Spearman and Kendall τ_b, controlled Kendall τ_b, and Top-1/Top-3 absolute PPL regret at 10M, 20M, 30M, and 50M parameters. Since the final error analysis informed Stage 2, the Stage 2 archive comparison is exploratory.

These commands run the benchmark stages individually. Times are typical measured wall-clock times on macOS arm64 with dependencies already installed. The Figure 1 command appears in the next section.

| Command | Running time | Expected output |
|---|---:|---|
| `python course/nsc-starter/check_starter.py` | ~0.2 s | Starter integrity, baseline, and reorder checks pass. |
| `python scripts/verify_baseline.py --no-write` | ~1 s | Passes baseline comparison at tolerance `1e-12`. |
| `python scripts/verify_adapter.py` | ~0.8 s | At β = 0 the adapter agrees with Original NSC on all 200 configurations. |
| `python -m examples.reorder_demo` | ~0.2 s | Original NSC ties both orders at 121.8202 and the signed scorer changes preference with the sign of β. |
| `python scripts/sweep_beta.py --output-dir work/repro/beta-sweep` | ~4 s | `work/repro/beta-sweep/beta_sweep.{csv,md,json}` with the development grid and selected settings. |
| `python scripts/build_tables.py --sweep-csv work/repro/beta-sweep/beta_sweep.csv --output-dir work/repro/stage1-dev` | ~1 s | `work/repro/stage1-dev/{ranking.md,budget.md,tables.json,beta-curve.csv,README.md}`. |
| `python scripts/stage2_comparison.py --output-dir work/repro/stage2` | ~1.4 s | `work/repro/stage2/stage2-comparison.{md,json}` with per-architecture scores and full metrics for seven methods on both splits. |
| `python scripts/eval_autoformer_stub.py --dry-run` | ~0.2 s | `PASS: wide-first > narrow-first > uniform-narrow` on three synthetic subnets. |

The Stage 2 output reproduces Table 1, including the final Stage 1 results and both ablations. The archived equivalent is [`results/ablations/stage2-comparison.md`](results/ablations/stage2-comparison.md). To run the course evaluator independently, `scripts/student_score.py` exposes the `score(config)` and `ablation(config)` entry points. Set `NSC_BETA`, `NSC_FORM` (`signed` or `exponential`), and `NSC_SCOPE` (`ffn` or `joint`) for the desired setting:

```sh
mkdir -p work/repro/final
python course/nsc-starter/evaluate.py --split final --output work/repro/final/baseline.json
NSC_BETA=-100 NSC_FORM=signed NSC_SCOPE=ffn python course/nsc-starter/evaluate.py --split final --student scripts/student_score.py --output work/repro/final/main.json
NSC_BETA=-100 NSC_FORM=exponential NSC_SCOPE=ffn python course/nsc-starter/evaluate.py --split final --student scripts/student_score.py --output work/repro/final/exponential.json
NSC_BETA=-1 NSC_FORM=signed NSC_SCOPE=joint python course/nsc-starter/evaluate.py --split final --student scripts/student_score.py --output work/repro/final/joint.json
```

Each evaluator command takes about 0.2–0.8 s. The four final Spearman ρ values are 0.9659, 0.9734, 0.9735, and 0.9662; the JSON files also contain the budget metrics. Use `--split development` and separate output paths to run the development evaluator. The one-command runner clears the adapter environment variables for its own checks.

For the architecture bootstrap and embedding group analysis, run the following in a Git checkout. The analysis takes about 4.5 s and writes `analysis.json`, `bootstrap.md`, `embedding-groups.md`, and `embedding-selection.csv` to the specified directory.

```sh
python scripts/supplementary_analysis.py --repeats 2000 --seed 20261128 --output-dir work/repro/supplementary
```

## Regenerating Figure 1

After running the benchmark workflow, plot the regenerated development curve as a vector PDF:

```sh
python scripts/make_figures.py --curve work/repro/stage1-dev/beta-curve.csv --output report/figure1.pdf
```

To plot directly from the archived curve, omit `--curve`. Both commands write `report/figure1.pdf`, which LaTeX embeds. Allow about 10 s for a fresh font cache. The plot shows Spearman ρ and global Kendall τ_b over the complete observed range of β magnitudes and metric values.

## Running the Causal FFN Layer-Order Study

The [Kaggle result JSON](results/causal/causal_ffn_results.json) contains all nine runs, validation curves, data and source hashes, sample SDs, within-seed contrasts, and frozen proxy rankings. The [original Kaggle notebook](experiments/causal-ffn-layer-order-study.ipynb) preserves the run-level console output. On a single Tesla T4 (PyTorch `2.11.0+cu130`, FP16), notebook wall time was **18.30 minutes**. Each run used 2,000 steps, 8,192,000 training tokens and 17,036,544 parameters. The paired seeds were 42, 43 and 44. The lowest mean test PPL was 116.5989 (`narrow-first`), followed by 117.1131 (`random`) and 118.2133 (`wide-first`).

### Current runner with CUDA, MPS, or CPU

Install PyTorch 2.4+ and `datasets` in the project environment. On an NVIDIA system use a CUDA-enabled PyTorch build compatible with the installed driver. The `auto` backend tries CUDA, then Apple Silicon MPS, then CPU. CUDA uses BF16 if supported, otherwise FP16 with gradient scaling. MPS and CPU use FP32. An explicit `--device cuda`, `--device mps`, or `--device cpu` requires that device. Add `--precision fp16` with CUDA to force the T4 precision.

```sh
python -m pip install 'torch>=2.4' 'datasets>=3.6'
python experiments/causal_ffn_order.py describe --context 256
python experiments/causal_ffn_order.py fetch
python experiments/causal_ffn_order.py pilot --device auto --steps 2000 --context 256 --batch-size 16 --output work/causal-pilot.json
python experiments/causal_ffn_order.py train --device auto --steps 2000 --context 256 --batch-size 16 --eval-every 200 --output work/causal-ffn-rerun.json
```

`describe` prints parameter counts and proxy rankings. `fetch` caches `Salesforce/wikitext` / `wikitext-2-raw-v1` under `work/datasets/wikitext-2`. The loader retries the mirror if the initial endpoint fails. Use `--cache-dir` for another cache location. Pass `--data-dir` to pilot and train to use local tokenized files (`wiki.train.tokens`, `wiki.valid.tokens`, `wiki.test.tokens`), including the exact Kaggle inputs prepared below. Use double quotes around dependency constraints on shells that need them.

The pilot always trains 100 steps for each order with seed 42. Its `--steps 2000` argument sets the projection budget. The train command writes `work/causal-ffn-rerun.json` and its `.csv` companion after each completed run. Append `--resume` to the identical train command to skip completed seed/order pairs and restart any interrupted run from step zero. The JSON is the authoritative checkpoint; its data hashes, code hash, backend, precision, and settings must match.

### Reproducing the archived Kaggle run

The archived measurements used **tokenized** `wikitext-2-v1` and the CUDA-only runner at commit `43ebd15826ea0077138fd22549c74b1e7c580db2`. That version wrote JSON after all nine runs. The commands below use its exact source and verify the source and input hashes against the archive before training. Run from a checkout containing that commit, with the project environment active and a CUDA-enabled PyTorch installation. The notebook records that original execution at [`experiments/causal-ffn-layer-order-study.ipynb`](experiments/causal-ffn-layer-order-study.ipynb).

### Using the Kaggle Notebook (`causal-ffn-layer-order-study.ipynb`)

[`experiments/causal-ffn-layer-order-study.ipynb`](experiments/causal-ffn-layer-order-study.ipynb) is a Kaggle-specific one-click runner (preserving the original T4 execution outputs) for the nine paired WikiText-2 runs (`wide-first`, `narrow-first`, `random` × seeds `42, 43, 44`). Because it uses `/kaggle/working` paths and checks for a CUDA GPU, run it on **Kaggle Notebooks** rather than directly on a local machine (for local CUDA/MPS/CPU runs, use `experiments/causal_ffn_order.py` above).

1. **Import**: In Kaggle, create a new Notebook and select **File → Import Notebook**, then upload `experiments/causal-ffn-layer-order-study.ipynb`.
2. **Session options**:
   - **Accelerator**: select **GPU T4 x2** or **GPU P100** (the notebook sets `CUDA_VISIBLE_DEVICES=0` so all runs stay on one GPU without DataParallel interference).
   - **Internet**: turn **Internet on** (required to clone the repo, install Python dependencies, and download `Salesforce/wikitext` `wikitext-2-v1`).
3. **Execute**: Click **Run All**, or use **Save Version → Save & Run All (Commit)** to run in the background (~18.3 minutes on a T4).
4. **Collect outputs**: After completion, download `/kaggle/working/causal_ffn_results.zip` from the right-hand **Output** panel. It bundles `causal_ffn_results.json`, `causal_ffn_results.csv`, `train_stdout.log`, and collected repository artifacts.

**What the notebook cells do:**
- **Steps 1–2**: Verify CUDA GPU availability (`torch.cuda.is_available()`) and Hugging Face connectivity, and create a timestamped output folder under `/kaggle/working/CS5491_Causal_FFN_Order/`.
- **Steps 3–4**: Clone this repository (or fall back to `/kaggle/input` if `causal_ffn_order.py` was uploaded as a dataset) and install `requirements.txt` plus `datasets`, `transformers`, `scipy`, `pandas`, and `tqdm`.
- **Steps 5–6**: Export `Salesforce/wikitext` (`wikitext-2-v1`) into `/kaggle/working/wikitext2/wiki.{train,valid,test}.tokens` and launch `causal_ffn_order.py train --data-dir /kaggle/working/wikitext2 --steps 2000 --batch-size 16 --eval-every 200 --context 256 --precision fp16`. To pin the exact archived revision inside Kaggle, run `!git checkout 43ebd15826ea0077138fd22549c74b1e7c580db2` in Step 3; to customize steps or batch size, edit `EXTRA_ARGS` in Step 6.
- **Step 7**: Archive all outputs into `/kaggle/working/causal_ffn_results.zip` and print previews of the generated JSON/CSV/Markdown files.

```sh
mkdir -p work/kaggle-repro
# Export the complete recorded revision, including its scoring code.
git archive 43ebd15826ea0077138fd22549c74b1e7c580db2 | tar -x -C work/kaggle-repro
python - <<'PY'
import hashlib
import json
from pathlib import Path
from datasets import load_dataset

reference = json.loads(Path('results/causal/causal_ffn_results.json').read_text(encoding='utf-8'))
root = Path('work/kaggle-repro')
source = root / 'experiments/causal_ffn_order.py'
assert hashlib.sha256(source.read_bytes()).hexdigest() == reference['source_sha256']
output = root / 'wikitext2'
output.mkdir(exist_ok=True)
data = load_dataset('Salesforce/wikitext', 'wikitext-2-v1')
for split, name in [('train', 'train'), ('validation', 'valid'), ('test', 'test')]:
    payload = '\n'.join(data[split]['text']).encode('utf-8')
    assert hashlib.sha256(payload).hexdigest() == reference['data_sha256'][name], name
    (output / f'wiki.{name}.tokens').write_bytes(payload)
PY
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=work/kaggle-repro/src python -u work/kaggle-repro/experiments/causal_ffn_order.py train --data-dir work/kaggle-repro/wikitext2 --steps 2000 --context 256 --batch-size 16 --eval-every 200 --precision fp16 --output work/kaggle-repro/causal_ffn_results.json
```

The current runner provides backend selection and resumption; backend, corpus or PyTorch changes can change the measured PPL.

## Preregistration & Verification

The AutoFormer and HAT blind evaluation was frozen at `c5c0381e49be578c69c6bff5937057e98cdf91dd`. The [`preregistration.bundle`](validation/preregistration.bundle) requires parent `648e0da53f485ceae19ab893355932cda68337c9`. From a writable checkout containing that parent:

```sh
git bundle verify validation/preregistration.bundle
git bundle list-heads validation/preregistration.bundle
git fetch validation/preregistration.bundle refs/heads/preregistration:refs/heads/preregistration
git show --stat c5c0381e49be578c69c6bff5937057e98cdf91dd
```

The expected bundle head is the full preregistration hash above. Use a separate checkout of the frozen commit for scoring so the evaluator can verify the source bytes:

```sh
git worktree add --detach work/preregistration preregistration
cd work/preregistration
```

The [frozen protocol](validation/preregistration.md#endpoints-and-invocation) gives the `validation/benchmark.py score` and `evaluate` commands and input schemas. `score` takes `autoformer` or `hat`, an architecture manifest, `--commit`, and `--output`. After sealing the scores, `evaluate` takes the sealed file, separately obtained labels, `--score-sha256`, `--label-source`, and `--output-dir`. The blind runs require aligned architecture and performance panels and are pending. The synthetic AutoFormer check in the benchmark runner is an adapter test.

## Running Unit Tests

```sh
python -m pytest
```

Expect **165 passed** in about 1–2 s. For Ruff and coverage, install `python -m pip install -e '.[dev]'` and run `make check`. The course integrity check is `python course/nsc-starter/check_starter.py`.

## Compiling the LaTeX Report

Build the [LaTeX source](report/final_report.tex) with Figure 1 from `report/`, then save the [submission PDF](docs/final-report-with-stage2.pdf) in `docs/`. Install Tectonic and Times New Roman for the XeTeX build. Tectonic needs access to a TeX resource bundle on its first run; if you already have a local bundle, pass `--bundle /path/to/bundle --only-cached`.

```sh
cd report
tectonic final_report.tex
mv final_report.pdf ../docs/final-report-with-stage2.pdf
```

On PowerShell, replace `mv` with `Move-Item -Force final_report.pdf ../docs/final-report-with-stage2.pdf`. Alternatively use a TeX Live installation with the `newtx` fonts and the standard packages in the preamble. Run pdfLaTeX twice to resolve references:

```sh
cd report
pdflatex -halt-on-error final_report.tex
pdflatex -halt-on-error final_report.tex
mv final_report.pdf ../docs/final-report-with-stage2.pdf
```

The optional historical proposal PDF builder uses `pdfplumber`, `pypdf`, `reportlab` and licensed Times New Roman regular and bold font files. With those dependencies installed, supply your font paths:

```sh
python scripts/build_proposal.py --regular-font /path/to/times.ttf --bold-font /path/to/timesbd.ttf
```

This regenerates `docs/archive/ProjectProposal-en.pdf`. See the [documentation index](docs/archive/README.md) for earlier milestones and project records.

## Script roles and local checks

`scripts/student_score.py` is the file-based course evaluator adapter. It imports
`score` and `ablation` from `cs5491_nsc.submission` and is covered by
`tests/test_submission.py`. `scripts/eval_autoformer_stub.py` supplies the
synthetic check in the reproduction runner. `scripts/build_proposal.py`
regenerates the historical proposal from `docs/archive/ProjectProposal-en.md`.

`results/tables/fig1-rho-vs-beta.png` is the default raster output of
`scripts/make_figures.py` and accompanies the archived tables.
`report/figure1.pdf` is the vector figure embedded in the report.

With development dependencies installed, run `make check starter demo verify baseline`.
Run `make reproduce` with the dependencies in `requirements.txt` to execute the
complete benchmark workflow. Set `PYTHON=/path/to/python` to select an environment.
