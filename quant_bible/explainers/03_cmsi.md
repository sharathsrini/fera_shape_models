# Module 3 - Cross-market correlation = CMSI

**Notebook:** `03_cmsi.ipynb`

## What this module does
Builds a Cross-Market Stress Index from the THE/TTF/JKM front-of-curve
log-returns: static + rolling correlations, Pearson vs Spearman, a
correlation-breakdown signal, and a positive-semidefinite (PSD) admissibility
guardrail that most ad-hoc correlation monitors skip.

## Map to the Quant Bible

| Step | Bible anchor | Detail |
|---|---|---|
| 3x3 correlation matrix on aligned log-returns | §2.5 *Covariance & Correlation*, **p. 9** | Pearson `ρ = Cov/√(VarVar)`. |
| Pearson **vs** Spearman, and their divergence | §5.1, **p. 27** (Spearman for heavy-tailed / ordinal) | Gas returns are heavy-tailed; a Pearson-Spearman gap flags tail-driven co-moves. |
| Rolling 21d/63d correlations -> breakdown signal | §2.5 **p. 9** (applied dynamically) | Decoupling of normally-coupled hubs (or sudden over-coupling) = cross-market stress. |
| CMSI = mean \|rolling corr − calm baseline\| | (methodology) | Lights up on the named stress windows. |
| PSD guardrail: eigenvalues ≥ 0, `det ≥ 0` | §7.2 *Jane Street*, **p. 38** (three-correlations problem) | Every correlation matrix is PSD; `det ≥ 0` bounds an unknown/noisy pair. |
| Reproduce the book's exact bound | §7.2 **p. 38** | `corr(X,Y)=0.9, corr(Y,Z)=0.8 ⇒ 0.46 ≤ corr(X,Z) ≤ 0.98`. |

## Key numbers
- Static Pearson: THE-TTF **0.999**, THE-JKM **0.46**, TTF-JKM **0.46**.
- Pearson − Spearman on the JKM pairs **≈ −0.11** (heavy-tail signature).
- p. 38 bound reproduced exactly: **0.46 ≤ c ≤ 0.98**.
- All rolling 63d estimates are PSD (min eigenvalue ≥ 0); det≥0 admissibility
  confirmed on the latest window.

## What CMSI can/can't say
It asserts **co-movement** and its breakdown - not causation. The causal layer
(Module 5) is where "TTF *drove* JKM" gets tested.

## Outputs
`figs/03_pearson_spearman.png`, `03_rolling_cmsi.png`, `03_psd_bound.png`.
