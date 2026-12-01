# AutoFormer and HAT independent validation preregistration

## Order of operations

Freeze this protocol, the evaluator and the seven scorer definitions in a local Git
commit before opening any candidate-level accuracy or BLEU results. Public results
are not claimed to be historically unpublished. A label custodian or a source with
separate files must furnish the candidate manifest without quality values, metrics
ranks, or any selection based on outcomes. Freeze the manifest SHA-256 and the
score file SHA-256 before opening labels. Record the official source revision,
dataset, evaluation split, checkpoint and release artifact for each cohort. No
new beta search, feature selection, outlier exclusion or parameter tuning is allowed.

## Inputs and eligibility

- **AutoFormer**: ImageNet validation Top-1 percentage from the official
  [Cream AutoFormer implementation](https://github.com/microsoft/Cream/tree/main/AutoFormer)
  or an official benchmark with directly traceable checkpoint and scoring protocol.
  Include all unique configurations in each eligible full cohort (same family,
  supernet checkpoint, image resolution and evaluation recipe). Restrict to
  the upstream `--change_qk` configuration. Require stable candidate ID,
  active depth, uniform sampled residual width, per-layer head counts and MLP
  ratios, and total sampled parameter count in integers. Exclude leaderboard-only,
  winner-only and latency-only records.
- **HAT**: Test BLEU from the official
  [HAT implementation and release](https://github.com/mit-han-lab/hardware-aware-transformers).
  Include all unique configurations in each eligible full cohort with identical
  dataset, direction, checkpoint lineage, evaluation split and BLEU recipe.
  Require total sampled parameter count and both stacks' active depths, embedding
  widths, layerwise FFN dimensions and attention heads, decoder cross-attention
  heads and encoder selection, and the linked upstream run's QKV projection width.
  Exclude latency-only rows and models selected for hardware leaderboards.
- Exclude any record missing admissible metadata before label exposure, with reason.
  Never align by row position, resource size, name alone or a guessed configuration.
  Within a cohort, deduplicate by active architecture signature before scoring and
  retain the lexicographically first stable ID. Normalize inactive entries away
  when preparing the manifest. If labels and IDs cannot be independently verified,
  the dataset is blocked rather than filled with proxy or synthetic values.

## Projection mapping and fixed scores

Matrices use input-by-output dimensions. Q/K/V are split per head and the output
projection remains whole. AutoFormer uses 64 channels per head in the required
path and an MLP width of `int(embed_dim * mlp_ratio)`. HAT splits the verified
`qkv_dim` across each layer's self- or cross-attention heads. Decoder cross-attention
uses decoder-width Q and encoder-width K/V, followed by the output projection to
the decoder width. Selecting several encoder layers concatenates memory along
the sequence axis and does not duplicate projection parameters. FFN uses both
linear weights. Bias, embedding, positional, normalization and classifier
parameters are excluded from scoring but included in the official count where
present. For HAT, reset the prefix and depth at each stack and sum the two scores.

The fixed seven methods are Original NSC, Main (−100), Exponential (−100),
Joint (−1), SNDA, Scale-only and Depth-only. Use `s=0.02` for original and Stage 1,
and for Depth-only. For signed and exponential context, use the preceding FFN
load with `q = 0.5 * residual_width * ffn_width * s**4`. SNDA and Scale-only
use the matrix-local scale `1/sqrt(max(m,n))`. SNDA and Depth-only weight each
layer by `1/sqrt(l)` with one-based depth. Scale-only and Original NSC are additive.

## Endpoints and invocation

Higher accuracy and BLEU are better. Compute global Spearman rho and Kendall tau-b
on the pooled eligible candidates. Controlled tau-b uses unordered pairs within a
cohort with identical residual widths (both widths for HAT) and a smaller-to-larger
total parameter ratio of at least 0.90. Primary contrast is SNDA minus Original NSC
in controlled tau-b; all other comparisons are descriptive. Canonicalize scores at
12 significant digits, use average ranks for ties, retain pair counts, and report
undefined statistics as NA. A combined correlation can reflect differences between
cohorts; the controlled comparison never pairs different cohorts.

The metadata JSON is an array of objects with exactly `id`, `cohort`,
`parameters`, `config` and `source` fields. The AutoFormer config contains
`layer_num`, `embed_dim`, `num_heads`, `mlp_ratio`; the HAT config contains
`encoder`, `decoder` and `qkv_dim`, using upstream sampled field names. The
separate label JSON must carry the same `id` and `config_sha256`, plus
`quality`. The custodian or source auditor verifies identity from upstream records.

Run these from a checkout that contains the frozen commit and exact scorer bytes:

```sh
python validation/benchmark.py score autoformer manifest.json --commit FREEZE_HASH --output sealed.json
python validation/benchmark.py evaluate sealed.json labels.json --score-sha256 SEAL_HASH --label-source OFFICIAL_SOURCE --output-dir results/validation/autoformer
```

For HAT use `score hat` with a separate manifest and output directory. Preserve
the sealed files, upstream metadata, provenance, and checksum records. A single
archive that exposes both IDs and quality must be split by a custodian before
the in-team scorer can use it for a blind run.
