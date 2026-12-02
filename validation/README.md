# Validation record

## Reproduced LiteTransformerSearch ablations

Run from the project root:

~~~sh
python -m pip install -r requirements.txt
python scripts/stage2_comparison.py --output-dir work/repro/stage2
~~~

[Full metrics and budgets](../results/ablations/stage2-comparison.md) and
[machine-readable results](../results/ablations/stage2-comparison.json) include
per-architecture scores, pair counts, whole- and controlled-panel correlations,
and all 16 split/budget/k combinations for each method. The protocol uses the
original 100+100 archive, negative PPL, and the original fixed tie-breaking seeds.
Scale-only matches SNDA on final controlled tau-b and 50M Top-1 regret. Its
global rank correlation is lower. Depth-only improves global rank correlations
relative to NSC on both splits but has lower controlled tau-b. These are
exploratory held-out comparisons because the final split informed Stage 2 design.

## External validation

The [preregistration](preregistration.md) and [evaluator](benchmark.py) were
committed before checking public release tables at
**c5c0381e49be578c69c6bff5937057e98cdf91dd** on 1 December 2026.
The main checkout's Git index is read-only, so the commit was made in an isolated
local checkout from the existing repository. The
[Git bundle](preregistration.bundle) preserves the actual commit and requires the
original parent 648e0da53f485ceae19ab893355932cda68337c9. It can be verified and
imported in a writable checkout containing that parent:

~~~sh
git bundle verify validation/preregistration.bundle
git fetch validation/preregistration.bundle preregistration:preregistration
git show --stat preregistration
~~~

Neither external run reached the scored-manifest stage. No candidate-level label
file was merged with scores and no external metrics were computed.

| Benchmark | Source audit and blocker |
|---|---|
| AutoFormer | [Official Cream release](https://github.com/microsoft/Cream/tree/main/AutoFormer) lists search code, checkpoints and selected subnet results. The [NSC reference repository](https://github.com/Optima-CityU/neural-spectral-capacity) mentions 1k architecture sets, but the sources checked supplied no accessible separate metadata-only panel and independently verifiable matching ImageNet validation labels. The original paper's high-performing subsets are outcome-selected and therefore ineligible. |
| HAT | The [official release](https://github.com/mit-han-lab/hardware-aware-transformers) lists hardware-selected checkpoint/BLEU rows, and reported parameter counts exclude embeddings and output layers. Its latency pipeline does not constitute a matched BLEU panel. No eligible full candidate panel with verified layer configurations, total parameters and aligned BLEU was obtained. |

Use the [preregistration commands](preregistration.md#endpoints-and-invocation)
from the frozen checkout once an eligible split release or a custodian is
available. Public release headline figures and leaderboard rows do not enter
the evaluator.

## Paired causal training

[Training script](../experiments/causal_ffn_order.py) uses frozen width orders,
identical per-seed batches, initial tensors matched by position for attention
and by width/occurrence for FFNs, and a fixed AdamW and warmup/cosine schedule.
With 128 context tokens, all three models have exactly **16,987,392** parameters.
[Computed architecture scores](causal-architecture-scores.json) require only
model definitions, so they contain no perplexity or timing observations.

The runner selects CUDA, MPS, then CPU when using the default `--device auto`.
CUDA uses bf16 when supported or fp16 with gradient scaling. MPS and CPU use
fp32. Use `--device mps` to require MPS. An explicit device failure stops before
any training. Record the actual backend and precision with the results.

Install PyTorch 2.4+ and Hugging Face `datasets` alongside the project's NumPy
and SciPy dependencies. By default, the script caches
[Salesforce WikiText-2 Raw](https://huggingface.co/datasets/Salesforce/wikitext)
under `work/datasets/wikitext-2`. The first load tries Hugging Face, then uses
`HF_ENDPOINT=https://hf-mirror.com` in a fresh downloader process if the first
attempt fails. `--cache-dir` sets the cache location. The optional `--data-dir`
still accepts the official tokenized `wiki.train.tokens`, `wiki.valid.tokens`,
and `wiki.test.tokens` files. Keep the source fixed across the pilot and training.
The script hashes the source content and fits its vocabulary on the train split.

~~~sh
python experiments/causal_ffn_order.py fetch
python experiments/causal_ffn_order.py pilot --device mps --output work/causal-mps-pilot.json
python experiments/causal_ffn_order.py train --device mps --steps FIXED_STEPS --output work/causal-mps-results.json
~~~

The pilot measures 100 steps per order at seed 42 and reports the first and
last ten-step mean losses. Its nine-run projection excludes held-out evaluation.
Use the measured throughput to choose one shared step and token budget. The
training command saves JSON and CSV after every completed seed/order run.
Rerun the identical command with `--resume` to continue from the JSON, which is
the authoritative checkpoint for rebuilding the CSV. The report records PPL
and paired differences only after all nine runs complete.
