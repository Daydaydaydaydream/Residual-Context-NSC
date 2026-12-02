## 5. Diagnostic Error Analysis & Zero-Tuning Extension

### 5.1 Stage 1 Error Analysis

On the final split, the Stage 1 main variant (β = −100) attains a global Spearman ρ of 0.973381. Among the 185 pairs matched on hidden width and a minimum-to-maximum total parameter ratio of at least 0.90, it reverses 58 PPL orderings and preserves 127, yielding a controlled Kendall τ_b of 0.372973. At the 50M cap, its top-ranked architecture has test PPL 28.8824, compared with 26.2937 for the pool oracle. The inversions and the budget gap motivate three hypotheses about the score.

- **Width inflation.** With a fixed initialization standard deviation of 0.02, increasing the larger matrix dimension $M$ increases the scale $s^2M$ inside the Marchenko–Pastur (MP) integral. The score therefore couples matrix shape with a size-dependent spectral scale.
- **Depth illusion.** Additive aggregation gives every extra layer a positive contribution. Stage 1 main discounts FFN capacity using prior-layer load while leaving attention additive, so the score can favor additional depth even when measured performance does not improve.
- **Head-count blind spot.** The attention score encodes the number and dimensions of heads through their projection shapes. Independent matrix capacities omit functional relationships such as redundancy and complementarity among learned heads.

### 5.2 Scale-Normalized Depth-Aware NSC

Let $M=\max(m,n)$ and define the matrix-local capacity

$$
\phi(m,n)=\psi_{\mathrm{MP}}(m,n,s_{\mathrm{crit}}(m,n)),\qquad
s_{\mathrm{crit}}(m,n)=\frac{1}{\sqrt{M}}.
$$

The dimensionless scale $s_{\mathrm{crit}}^2 M=1$ is shared across matrices, while the smaller dimension and aspect ratio continue to determine capacity. For a decoder of hidden width $d$ with $H_l$ heads and FFN width $f_l$ at layer $l$, we define

$$
A_l=3H_l\phi(d,d/H_l)+\phi(d,d),\qquad
F_l=2\phi(d,f_l),\qquad
S_{\mathrm{SNDA}}=\sum_{l=1}^{L}\frac{A_l+F_l}{\sqrt l}.
$$

Motivated by residual branch scaling, the fixed inverse-square-root factor discounts the contributions of attention and FFN jointly as depth increases. For otherwise identical adjacent layers, placing the larger FFN capacity first increases the score by $\big(l^{-1/2}-(l+1)^{-1/2}\big)(F_{\mathrm{wide}}-F_{\mathrm{narrow}})$. The rule requires no search over the initialization scale, depth exponent, or context coefficient.

### 5.3 Exploratory Comparison Results

We rank architectures against negative validation PPL on development and negative test PPL on final. Each split contains 100 architectures, with 180 and 185 controlled pairs, respectively. Regret is the difference in PPL between the chosen architecture and the best architecture in the 50M parameter pool. The tuning count records the number of score hyperparameters selected by development grid search.

| Split | Method | Tuned Hyperparams | Spearman ρ | Global τ_b | Controlled τ_b | 50M Top-1 regret |
|---|---|---|---:|---:|---:|---:|
| Dev | Original NSC | 0 | 0.969745 | 0.861414 | 0.622222 | 0.0886 |
| Dev | Stage 1 main (β = −100) | 1 (grid search) | 0.972817 | 0.879596 | 0.666667 | 0.0886 |
| Dev | Stage 1 exponential (β = −100) | 1 (grid search) | 0.972241 | 0.881616 | 0.600000 | 0.0886 |
| Dev | Stage 1 joint (β = −1) | 1 (grid search) | 0.970153 | 0.863434 | 0.633333 | 0.0886 |
| Dev | Stage 2 SNDA | 0 | **0.975266** | 0.878788 | 0.633333 | 0.0886 |
| Final | Original NSC | 0 | 0.965941 | 0.843232 | 0.329730 | 1.3715 |
| Final | Stage 1 main (β = −100) | 1 (grid search) | 0.973381 | 0.869899 | 0.372973 | 2.5887 |
| Final | Stage 1 exponential (β = −100) | 1 (grid search) | 0.973465 | 0.876364 | 0.383784 | 2.5887 |
| Final | Stage 1 joint (β = −1) | 1 (grid search) | 0.966205 | 0.844040 | 0.329730 | 1.3715 |
| Final | Stage 2 SNDA | 0 | **0.977978** | 0.875152 | **0.394595** | **1.3291** |

Stage 2 achieves the highest Spearman ρ on both splits and the highest controlled τ_b on final. It resolves eight of main's final controlled inversions and introduces six, reducing the total from 58 to 56. Final 50M Top-1 regret falls from 2.5887 to 1.3291 PPL. The remaining seven final budget cells and all eight development budget cells match main. Main retains the higher development controlled τ_b, and exponential attains the highest global τ_b on both splits.

### 5.4 Methodological Boundaries

Stage 2 was formulated after inspection of final-split errors. Its final results therefore constitute **Exploratory Validation** and cannot serve as an independent blind test. The controlled comparison matches hidden width and approximate parameter count. Other architectural factors can vary, and pairs share architectures, precluding an independent-pair interpretation. The 200 budget repetitions randomize score ties only and provide no estimate of training noise. The reported point estimates support descriptive comparisons. They establish neither statistical significance nor a causal performance advantage.

The three proposed mechanisms are diagnostic hypotheses. The MP critical scale denotes a unit spectral scale, and the depth factor defines a scoring prior. Neither establishes a network-level criticality or variance propagation result. The structural correction targets scale and depth, while the functional effects of attention head count remain open.

## 6. Roadmap Toward Independent Validation

**Cross-space blind evaluation.** Preregister the frozen scorer, matrix mappings, candidate manifest, baselines, and primary endpoints before revealing subnet outcomes. Begin with AutoFormer Tiny, Small, and Base on ImageNet. Use HAT as a separate encoder–decoder replication, with its cross-attention and scoring conventions fixed before accessing the corresponding labels. Compare global agreement, controlled ranking, and budget regret under identical candidate pools. Quantify paired method differences with architecture-level resampling.

**Controlled training from scratch.** Preregister a 15M–30M experiment in which only the FFN width order varies within each matched set. Hold depth, hidden width, per-layer head counts, the FFN width multiset, embedding configuration, and total parameter count fixed. Compare wide-first, narrow-first, and random permutations under identical data, optimization budgets, and paired training seeds. Define the primary endpoint as the paired held-out PPL difference between wide-first and narrow-first. Include scale-only and depth-only scoring ablations to identify which component predicts the observed ordering.
