# Stage 2 comparison and ablations

复现：`python scripts/stage2_comparison.py`。Stage 1 beta 固定取自 `docs/archive/selected-settings.md`，本脚本不调参。

排序目标为负 PPL：dev 使用 valid_ppl，final 使用 test_ppl。受控配对：相同 d_model 且 min(total)/max(total) ≥ 0.90；并列前将分数规范化为 12 位有效数字。

绝对遗憾 = 所选 Top-k 中最佳 PPL − 预算池最佳 PPL；预算使用存档 total 参数量（含嵌入）。200 次重复仅用于随机打破评分并列，种子 202627 + budget + k，并非训练种子不确定性。

## development (100 architectures; 180 controlled pairs)

| method | Spearman rho | Global Kendall tau_b | Controlled tau_b |
|---|---:|---:|---:|
| baseline | 0.969745 | 0.861414 | 0.622222 |
| main(beta=-100) | 0.972817 | 0.879596 | 0.666667 |
| exponential(beta=-100) | 0.972241 | 0.881616 | 0.600000 |
| joint(beta=-1) | 0.970153 | 0.863434 | 0.633333 |
| Stage 2 (0 hyperparameters) | 0.975266 | 0.878788 | 0.633333 |
| Scale-only | 0.939754 | 0.809697 | 0.622222 |
| Depth-only | 0.971053 | 0.869091 | 0.566667 |

| method | 10M Top-1 | 10M Top-3 | 20M Top-1 | 20M Top-3 | 30M Top-1 | 30M Top-3 | 50M Top-1 | 50M Top-3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| candidates | 24 | 24 | 65 | 65 | 83 | 83 | 96 | 96 |
| baseline | 1.9408 | 0.0000 | 3.1748 | 0.5650 | 1.8061 | 0.0846 | 0.0886 | 0.0886 |
| main(beta=-100) | 0.0000 | 0.0000 | 3.1748 | 0.0000 | 1.8061 | 0.0846 | 0.0886 | 0.0886 |
| exponential(beta=-100) | 0.0000 | 0.0000 | 3.1748 | 0.5650 | 1.8061 | 0.0846 | 0.0886 | 0.0886 |
| joint(beta=-1) | 0.0000 | 0.0000 | 3.1748 | 0.5650 | 1.8061 | 0.0846 | 0.0886 | 0.0886 |
| Stage 2 (0 hyperparameters) | 0.0000 | 0.0000 | 3.1748 | 0.0000 | 1.8061 | 0.0846 | 0.0886 | 0.0886 |
| Scale-only | 1.9408 | 0.0000 | 0.5650 | 0.0000 | 1.8061 | 0.0000 | 1.5475 | 0.0886 |
| Depth-only | 0.0000 | 0.0000 | 3.1748 | 0.5650 | 1.8061 | 0.0846 | 0.0886 | 0.0886 |

Stage 2 的提出受此前 final 错例诊断启发，因此其 final 指标属于探索性验证（Exploratory Validation），而非独立盲测。

Stage 2 was motivated by prior final-split error analysis. Its final metrics are exploratory validation, not an independent blind test.

## final (100 architectures; 185 controlled pairs)

| method | Spearman rho | Global Kendall tau_b | Controlled tau_b |
|---|---:|---:|---:|
| baseline | 0.965941 | 0.843232 | 0.329730 |
| main(beta=-100) | 0.973381 | 0.869899 | 0.372973 |
| exponential(beta=-100) | 0.973465 | 0.876364 | 0.383784 |
| joint(beta=-1) | 0.966205 | 0.844040 | 0.329730 |
| Stage 2 (0 hyperparameters) | 0.977978 | 0.875152 | 0.394595 |
| Scale-only | 0.956568 | 0.821818 | 0.394595 |
| Depth-only | 0.969541 | 0.857374 | 0.286486 |

| method | 10M Top-1 | 10M Top-3 | 20M Top-1 | 20M Top-3 | 30M Top-1 | 30M Top-3 | 50M Top-1 | 50M Top-3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| candidates | 25 | 25 | 57 | 57 | 79 | 79 | 96 | 96 |
| baseline | 0.0000 | 0.0000 | 1.1363 | 0.8499 | 1.6209 | 0.7717 | 1.3715 | 1.3291 |
| main(beta=-100) | 0.0000 | 0.0000 | 1.1363 | 0.8499 | 1.6209 | 0.7717 | 2.5887 | 1.3291 |
| exponential(beta=-100) | 0.0000 | 0.0000 | 1.1363 | 0.8499 | 1.6209 | 0.7717 | 2.5887 | 1.3291 |
| joint(beta=-1) | 0.0000 | 0.0000 | 1.1363 | 0.8499 | 1.6209 | 0.7717 | 1.3715 | 1.3291 |
| Stage 2 (0 hyperparameters) | 0.0000 | 0.0000 | 1.1363 | 0.8499 | 1.6209 | 0.7717 | 1.3291 | 1.3291 |
| Scale-only | 1.9959 | 0.7821 | 1.1363 | 0.8499 | 1.6209 | 0.0009 | 1.3291 | 1.3291 |
| Depth-only | 0.0000 | 0.0000 | 10.9133 | 0.8499 | 1.6209 | 0.7717 | 2.5887 | 1.3291 |

Stage 2 的提出受此前 final 错例诊断启发，因此其 final 指标属于探索性验证（Exploratory Validation），而非独立盲测。

Stage 2 was motivated by prior final-split error analysis. Its final metrics are exploratory validation, not an independent blind test.
