# Validation record

## Reproduced LiteTransformerSearch ablations

Run from the project root:

~~~sh
python -m pip install -r requirements.txt
python scripts/stage2_comparison.py --output-dir results/ablations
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

The available Apple M5 environment did not expose CUDA to PyTorch. The
[official WikiText-2 source](https://huggingface.co/datasets/Salesforce/wikitext)
was identified, but the direct file request timed out and no local official split
was present. The speed pilot stopped before the first step. Zero of nine
training runs completed, so there is no measured convergence, PPL, SD, or
projected runtime.

The script expects the official tokenized WikiText-2 files
\`wiki.train.tokens\`, \`wiki.valid.tokens\`, and \`wiki.test.tokens\`, as distributed
in the [WikiText release](https://www.salesforce.com/blog/the-wikitext-long-term-dependency-language-modeling-dataset).
It hashes them and derives a fixed train-only vocabulary of at most 16,384
tokens, including unknown and end-of-line tokens. PPL is specific to that vocabulary.
On a CUDA host with PyTorch 2.4+, use the same precision, context and batch size
for both commands:

~~~sh
python experiments/causal_ffn_order.py describe
python experiments/causal_ffn_order.py pilot --data-dir /path/to/wikitext-2 --output work/causal-pilot.json
python experiments/causal_ffn_order.py train --data-dir /path/to/wikitext-2 --steps FIXED_STEPS --output work/causal-results.json
~~~

The pilot measures 100 steps for each order at seed 42 and uses the train split
alone. Select one shared step count from real timing before the nine runs,
leaving time for held-out evaluation. The output reports training time separately
from validation; the timing factor is not a convergence estimate. The full run
reports validation curves, final validation and test PPL, means, sample SDs,
paired differences, and all fixed scoring predictions. Set \`--precision fp16\`
on both commands for devices without bf16 support.
