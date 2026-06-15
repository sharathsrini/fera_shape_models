# Module 0 - Preprocessing & normalization

**Notebook:** `00_preprocessing.ipynb`  ·  **Code:** `fera_common.py`

## What this module does
Turns the raw FERA WIDE file into clean, comparable per-market curve matrices and
*justifies* the modelling choices using the Quant Bible's case-study discipline:
**encode -> normalize -> check distributional shape -> check correlation.**

## Map to the Quant Bible

| Step in the notebook | Bible anchor | Why it transfers |
|---|---|---|
| Build per-market matrices `X` (dates x M1..M35); EUR-normalized -> comparable | §5.1 *Two Sigma - NY Housing*, **p. 26** (encode each variable so regression is well-posed) | A forward curve is a feature vector; the columns must be commensurate just like beds/baths/sqft. |
| QQ plots + skew table: levels are right-skewed (~2.3), `log(level)` near-symmetric (~0.9) | §5.1, **p. 26** (square footage is **lognormal** -> take logs) | Gas prices share the housing shape: non-negative, long right tail. Logs straighten it. |
| Adopt **log-returns** `R = log(X).diff()` | §5.1 **p. 26** + Citadel **pp. 44-45** (first differencing -> mean 0) | Levels are non-stationary; the first difference of logs is the stationary object for correlation/inference. |
| M36 handled explicitly (drop by default; linear extrapolation on request) | §5.1 **p. 27** (missing-data / encoding hygiene) | All 63 NaNs live in M36; dropping avoids imputation artefacts, and the decision is documented, not silent. |
| Cyclical month encoding `sin/cos(2π·m/12)` | §5.3 *CitiBikes*, **p. 29** (cyclical variables: the Dec->Jan wrap) | Gas curves are seasonal (winter premium); the trig encoding keeps the cycle continuous. |
| Calm baseline `2021-01..2021-09` fixed in code | (methodology) | Detectors are fit on calm, scored out-of-sample - never fit on the events you detect. |

## Key numbers
- Markets THE/TTF/JKM; 1301/1300/1289 dates; 2021-01-04 -> 2026-01-30.
- All 63 NaNs are in M36 (confirmed); M1..M35 fully populated.
- M1 skew: THE 2.24 / TTF 2.24 / JKM 1.63 (level) -> 0.87 / 0.88 / 0.70 (log).

## Outputs
`figs/00_qq_lognormal.png`, `00_m36_handling.png`, `00_cyclical_month.png`,
`00_mean_curves.png`, and the reusable API in `fera_common.py`.
