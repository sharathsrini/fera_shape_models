# FERA × Quant Bible — Learning-by-Derivation Modules

Re-derive each FERA detector from the chapter of the *Quant Bible* (MIT Sloan
Business Club) that underpins it, using the real FERA forward-curve data. Every
module is self-contained: a runnable notebook, a one-page markdown explainer that
ties the math back to a Bible page, and figures in `figs/`.

Page references point to the printed footer numbers in *QUANT BIBLE, MIT Sloan
Business Club*.

## Layout

```
quant_bible/
├── fera_common.py            # shared conventions (matrices, log-returns, splits,
│                             # cyclical encoding, calm baseline, stress windows,
│                             # the PCA shape score reused by Modules 1 & 4)
├── 00_preprocessing.ipynb    # encode → normalize → lognormal → log-returns
├── 01_base_rate.ipynb        # Bayes/Ebola precision ceiling under rarity
├── 02_pca_shape.ipynb        # ★ SVD level/slope/curvature shape detector
├── 03_cmsi.ipynb             # cross-market correlation + PSD guardrail
├── 04_inference.ipynb        # CLT/z/F principled thresholds & block gate
├── 05_causal.ipynb           # OVB / FX confounder / regression anatomy
├── 06_synthesis.md           # bias-variance map of the whole ensemble
├── 06_synthesis_fig.py       # generates figs/06_bias_variance_map.png
├── explainers/00..05.md      # one-page math→Bible mappings
└── figs/                     # all generated figures
```

The `.py` files are the [jupytext](https://jupytext.readthedocs.io/) "percent"
sources paired with each notebook; edit either and re-sync.

## Data

The modules expect `FERA_ML_WIDE.csv` and `FERA_ML_LONG.csv` in the repo root
(`fera_common.py` locates them automatically; it also falls back to the repo's
`ml_wide.csv` / `ml_long.csv`). Canonical extract: 3,890 forward curves
(THE/TTF/JKM, 2021-01-04 → 2026-01-30), M1..M35 fully populated, all 63 NaNs in
M36. WIDE prices are EUR-normalized; LONG carries `PRICE_NATIVE`, `PRICE_EUR`,
`FX_RATE` (the Module-5 confounder).

## Running

```bash
pip install numpy pandas scipy matplotlib scikit-learn statsmodels jupytext nbconvert
cd quant_bible

# run a source directly (figures land in figs/)
MPLBACKEND=Agg python3 02_pca_shape.py

# or (re)build an executed notebook from its .py source
jupytext --to notebook --output 02_pca_shape.ipynb 02_pca_shape.py
jupyter nbconvert --to notebook --execute --inplace 02_pca_shape.ipynb
```

## Dependency order

```
0 Preprocessing ──┬──> 2 PCA shape ──┬──> 4 Inference/thresholds ──┐
                  │                  │                              ├──> 6 Synthesis
                  ├──> 3 CMSI ───────┘                              │
                  └──> 5 Causal/econometrics ───────────────────────┘
1 Base-rate reframe: do early (needs only a flag rate from 2).
```

Core spine: **0 → 2 → 3 → 4**. Model-risk-grade additions: **1, 5, 6**.

## Bible concept → FERA component

| Bible concept (page) | FERA component | Module |
|---|---|---|
| Bayes / Ebola test (5-6) | precision ceiling under rare anomalies | 1 |
| Covariance & correlation (9) | CMSI core | 3 |
| LLN / CLT / CI (10-11) | threshold calibration | 4 |
| z-test vs F-test (16-17) | per-tenor vs block-level gating | 4 |
| SVD / PCA / ridge / PCR (18-20) | PCA shape detector | 2 |
| "double data → same PCs" (21) | PCA robustness check | 2 |
| Selection bias / OVB / CIA (22-25) | cross-market causal attribution + FX | 5 |
| Housing-case preprocessing (26-27) | EDA discipline, log-returns, Spearman | 0 |
| CitiBike cyclical encoding (29) | seasonal features | 0 |
| Three-correlations PSD (38) | rolling-correlation validity guardrail | 3 |
| Sequence of differences = 2σ² (45) | returns-not-levels justification | 5 |
| Bias-variance / df (12-15) | ensemble design rationale | 6 |
| Kelly criterion (49) | (optional) confidence → position sizing | 6 |
