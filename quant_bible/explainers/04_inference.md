# Module 4 - Statistical inference & principled thresholds

**Notebook:** `04_inference.ipynb`

## What this module does
Replaces FERA's magic-number thresholds with statistics: CLT-justified z-score
flags, CLT confidence bands, a Bernoulli flag-rate sanity bound, and a
block-level F-style joint gate over adjacent tenors.

## Map to the Quant Bible

| Step | Bible anchor | Detail |
|---|---|---|
| z-thresholds from normal quantiles (`z>2.78` ⇒ FPR≈0.27%) | §3.1 *LLN/CLT*, **pp. 10-11** | A flag cutoff is a CLT quantile, not a hand-tuned constant. |
| CLT band on the daily mean move `m_t ~ N(μ_c, σ_c²)` | §3.2 *Confidence Intervals*, **p. 11** | Calm-estimated band; flag dates outside. **Not** `σ/√35` - the 35 tenors are ~0.99 correlated, so they are not 35 independent samples. |
| Bernoulli `p(1−p) ≤ 1/4` flag-rate bound | §3.2, **p. 11** | Worst-case half-width `1.96/(2√n)`; the naive 85% flag rate sits far outside the admissible band ⇒ broken threshold (Module 1 cross-check). |
| Block **F-test** (Hotelling `T²` ⇒ `F`) over M1..M6 | §4.3, **pp. 16-17** | A *group* can be jointly significant when no single member is - the t-vs-F distinction. Uses the calm **covariance**, so it sees an unusual joint *pattern*, not just big marginal moves. |

## Key numbers
- Daily-move 3σ band (THE): **7.5%** of dates outside.
- Bernoulli admissible band around α=0.27%: **[0, 1.84%]**; naive calm z>3 =
  **85.4%** (OUTSIDE ⇒ broken), robust z>3 = **2.2%**.
- Block Hotelling F: **139** dates are jointly anomalous (F>2.15) while **no
  single tenor** crosses |z|>2 - exactly what a block-level gate is for.

## Why it matters for FERA gating
Per-tenor flags miss coordinated front-curve moves; the F-style block gate
catches them with a calibrated false-positive rate instead of a tuned constant.

## Outputs
`figs/04_clt_ci.png`, `04_t_vs_f.png`.
