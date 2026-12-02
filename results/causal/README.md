# WikiText-2 causal FFN ordering study

[causal_ffn_results.json](causal_ffn_results.json) contains nine measured runs
for wide-first, narrow-first, and random FFN ordering across seeds 42, 43, and 44.
Each run used 17,036,544 parameters, 2,000 steps, context 256, batch size 16,
and 8,192,000 training tokens on a Tesla T4 in FP16.

The JSON preserves source and dataset hashes, validation curves, proxy rankings,
sample standard deviations, and paired contrasts.
The [executed Kaggle notebook](../../experiments/causal-ffn-layer-order-study.ipynb)
records the original run.

Follow [the archived-run reproduction instructions](../../README.md#reproducing-the-archived-kaggle-run)
for the exact source revision and tokenized WikiText-2 inputs, or [the Kaggle notebook guide](../../README.md#using-the-kaggle-notebook-causal-ffn-layer-order-studyipynb) to run the `.ipynb` on Kaggle.
