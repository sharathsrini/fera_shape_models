# Module 5 - The econometric / causal layer (cross-market attribution)

**Notebook:** `05_causal.ipynb`

## What this module does
Moves from *correlation* (Module 3) to a defensible *causal attribution* claim,
and pins down what CMSI can and cannot assert about **why** a market moved. The
LONG file's `PRICE_NATIVE` / `PRICE_EUR` / `FX_RATE` give a built-in confounder.

**Data note.** THE and TTF are natively EUR (no FX); **JKM is quoted in USD**, so
its `PRICE_EUR` bakes in the EUR/USD move. The clean OVB experiment is therefore
`dlog(JKM_EUR) ~ dlog(TTF_EUR)` with `dlog(FX)` as the omitted variable.

## Map to the Quant Bible

| Step | Bible anchor | Detail |
|---|---|---|
| OVB: short (no FX) vs long (+FX); `β_s − β_l` = bias | §4.6, **pp. 22-24** | The TTF-coefficient change *is* the measured omitted-variable bias. |
| Decomposition `β_s − β_l = π₁·γ` | §4.6, **pp. 24-25** | `γ` = FX effect in long; `π₁` = FX regressed on TTF. Identity holds to 1e-16. |
| Selection-on-observables / CIA | §4.6, **pp. 23-24** | Conditioning on FX is the observable we control for. |
| Regression anatomy (FWL): `β = Cov(Y, X̃)/Var(X̃)` | §4.6, **p. 24** | Net cross-market effect after partialling out the third market - matches the multivariate β exactly. |
| Grouped data: front-6 averages recover the same β | §4.6, **p. 25** | Aggregates recover the population coefficient. |
| First-differencing ⇒ mean 0, variance `2σ²`, lag-1 ρ `−0.5` | §7.6 *Citadel*, **pp. 44-45** | Justifies modelling **log-returns, not levels and not double-differences**. |

## Key numbers
- OVB: `β_short=0.539`, `β_long=0.530`, `β_s−β_l=0.0092 = π₁·γ` (exact).
- FX is a **strong-effect but weak confounder**: `γ=0.83` (≈1, multiplicative)
  yet `π₁=0.011` (FX ⊥ TTF) ⇒ negligible bias - the MHE point on p. 24.
- Anatomy: TTF→THE = **0.995** both multivariate and residual-on-residual.
- Grouped (front-6): TTF→THE = **1.004** (stable).
- Over-differencing: `Var(diff)/Var(r) = 2.08`, lag-1 autocorr `−0.49` ✓.

## Model-risk takeaway
CMSI may assert co-movement and, under selection-on-observables with FX
controlled, a *net* directional effect - **but not unconditional causation.**

## Outputs
`figs/05_ovb.png`, `05_diff_doubles_var.png`.
