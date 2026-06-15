# %% [markdown]
# # Module 0 - Preprocessing & normalization
#
# **Bible anchor:** SS5.1 *Two Sigma - NY Housing Prices* (pp. 26-27): encoding,
# normalization, the lognormal log-transform argument, Spearman for mixed
# continuous/ordinal variables. SS5.3 *CitiBikes* (p. 29): cyclical encoding of
# month/season.
#
# **Goal.** Turn the raw FERA WIDE file into clean, comparable curve matrices and
# *justify* the modelling choices the same way the housing case does:
# **encode -> normalize -> check distributional shape -> check correlation.**
#
# We end with: per-market matrices `X` (dates x M1..M35), the lognormal evidence
# that licenses **log-returns**, an explicit M36 decision, a cyclical month
# encoding, and the calm-baseline constant - all wired into `fera_common.py`.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import fera_common as fc

warnings.filterwarnings("ignore")
FIGS = "figs"
pd.set_option("display.width", 120)

# %% [markdown]
# ## 1. Build per-market curve matrices
#
# One forward curve per row in the WIDE file. We pivot to `X = (TRADE_DATE x
# M1..M35)` per market. Prices are EUR-normalized, so the three markets are
# directly comparable (this is the analogue of the housing case "encode each
# variable so regression is well-posed" step).

# %%
X = {m: fc.curve_matrix(m) for m in fc.MARKETS}
for m, Xm in X.items():
    print(f"{m}: {Xm.shape[0]} dates x {Xm.shape[1]} tenors "
          f"[{Xm.index.min().date()} -> {Xm.index.max().date()}]  NaNs={int(Xm.isna().sum().sum())}")

# %% [markdown]
# ### Where are the NaNs? (M36 only)
# The plan states all 63 NaNs live in M36; confirm directly on the full M1..M36
# grid so the M1..M35 default is defensible.

# %%
full = fc.load_wide()[fc.ALL_TENORS]
nan_by_tenor = full.isna().sum()
print("NaNs by tenor (non-zero only):", nan_by_tenor[nan_by_tenor > 0].to_dict())
print("Total NaNs:", int(nan_by_tenor.sum()))

# %% [markdown]
# ## 2. Distributional shape -> the lognormal / log-transform argument
#
# Housing case (p. 26): square footage is non-negative, right-skewed with a long
# right tail -> **lognormal** -> take logs before modelling. Gas price *levels*
# are exactly the same shape (a floor near zero, occasional blow-ups). We show
# skew collapses under `log`, which is what licenses working in **log-returns**.

# %%
rows = []
for m in fc.MARKETS:
    lvl = X[m]["M1"].dropna()
    rows.append({
        "market": m,
        "skew(level)": stats.skew(lvl),
        "skew(log level)": stats.skew(np.log(lvl)),
        "kurtosis(level)": stats.kurtosis(lvl),
        "kurtosis(log level)": stats.kurtosis(np.log(lvl)),
    })
skew_tbl = pd.DataFrame(rows).set_index("market").round(3)
print(skew_tbl)

# %% [markdown]
# Right-skew on the level (~2.3 for THE/TTF, ~1.6 for JKM) drops toward ~0.9 in
# log space - "near-symmetric", the same verdict the housing case reaches for
# square footage. QQ plots make the same point visually.

# %%
fig, axes = plt.subplots(2, len(fc.MARKETS), figsize=(13, 7))
for j, m in enumerate(fc.MARKETS):
    lvl = X[m]["M1"].dropna()
    stats.probplot(lvl, dist="norm", plot=axes[0, j])
    axes[0, j].set_title(f"{m}  M1 level  (skew={stats.skew(lvl):.2f})")
    stats.probplot(np.log(lvl), dist="norm", plot=axes[1, j])
    axes[1, j].set_title(f"{m}  log(M1)  (skew={stats.skew(np.log(lvl)):.2f})")
for ax in axes.ravel():
    ax.get_lines()[0].set_markersize(3)
fig.suptitle("QQ plots: price levels are right-skewed; log(level) is near-normal "
             "(Bible p. 26 lognormal argument)", y=1.0)
fig.tight_layout()
fig.savefig(f"{FIGS}/00_qq_lognormal.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ### Adopt log-returns
# `R = log(X).diff()`. Day-over-day, per tenor. Levels are non-stationary and
# heavy-tailed; the first-difference of logs is the stationary, mean-~0 object
# we will feed to every downstream correlation/inference step. (The "why
# differences, not levels" argument is made rigorous in Module 5 via the Citadel
# sequence-of-differences result, pp. 44-45.)

# %%
R = {m: fc.log_returns(X[m]) for m in fc.MARKETS}
for m in fc.MARKETS:
    r = R[m].stack()
    print(f"{m}: log-returns shape {R[m].shape}, mean={r.mean():.2e}, std={r.std():.4f}")

# %% [markdown]
# ## 3. Handle M36 explicitly
#
# **Decision: default to M1..M35 (drop M36), and offer linear extrapolation only
# when a module genuinely needs the 36-month point.** Rationale: every NaN in the
# file is in M36, so dropping it keeps the matrix fully populated with no
# imputation artefacts. When needed, `curve_matrix(market, interpolate_m36=True)`
# extends the M34->M35 slope by one step. We visualize that the extrapolated
# point sits naturally on the long end.

# %%
Xi = fc.curve_matrix("THE", interpolate_m36=True)
sample = Xi.iloc[-1]
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(range(1, 36), sample[fc.TENORS].values, "o-", label="M1..M35 (observed)")
ax.plot([35, 36], [sample["M35"], sample["M36"]], "r--o", label="M36 (extrapolated)")
ax.set_xlabel("tenor (month offset)")
ax.set_ylabel("EUR price")
ax.set_title(f"THE forward curve {Xi.index[-1].date()} - M36 linear extrapolation from M34->M35 slope")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIGS}/00_m36_handling.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Cyclical month encoding (CitiBike trick, p. 29)
#
# Gas curves are strongly seasonal (winter premium). A naive integer month 1..12
# breaks the Dec->Jan wrap. The Bible's CitiBike fix is `sin/cos(2*pi*month/12)`,
# which keeps the cycle continuous. This becomes a covariate for later modules
# and mirrors the seasonal intent of the convolutional autoencoder in the repo.

# %%
cyc = fc.cyclical_month(X["THE"].index)
months = pd.DatetimeIndex(X["THE"].index).month
fig, ax = plt.subplots(figsize=(5.5, 5.5))
sc = ax.scatter(cyc["month_cos"], cyc["month_sin"], c=months, cmap="twilight", s=12)
ax.set_aspect("equal")
ax.set_xlabel("cos(2*pi*m/12)")
ax.set_ylabel("sin(2*pi*m/12)")
ax.set_title("Cyclical month encoding (Bible p. 29):\nDec and Jan are neighbours on the circle")
plt.colorbar(sc, ax=ax, label="calendar month")
fig.tight_layout()
fig.savefig(f"{FIGS}/00_cyclical_month.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Calm baseline & mean curves
#
# The calm training window is **2021-01 -> 2021-09** (pre-invasion). Every
# detector is fit here and scored out-of-sample. We also plot the mean curve per
# market as a sanity check that the EUR normalization makes the three markets
# comparable in shape.

# %%
print(f"Calm window: {fc.CALM_START.date()} -> {fc.CALM_END.date()}")
for m in fc.MARKETS:
    calm, rest = fc.split_calm(X[m])
    print(f"  {m}: calm={calm.shape[0]} dates, eval={rest.shape[0]} dates")

fig, ax = plt.subplots(figsize=(9, 4))
for m in fc.MARKETS:
    ax.plot(range(1, 36), X[m].mean(axis=0).values, "o-", ms=3, label=m)
ax.set_xlabel("tenor (month offset)")
ax.set_ylabel("mean EUR price")
ax.set_title("Mean forward curve by market (EUR-normalized -> shape-comparable)")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIGS}/00_mean_curves.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Summary
# * Per-market matrices `X` are clean (M1..M35, zero NaNs) and comparable.
# * Price levels are lognormal -> we model in **log-returns** `R = log(X).diff()`.
# * M36 is dropped by default; extrapolation is available on request.
# * A cyclical month encoding is wired in for downstream seasonal features.
# * The calm baseline (2021-01..2021-09) is fixed in `fera_common.py`.
#
# All reusable pieces now live in `fera_common.py`; every later module imports
# them so the conventions never drift. See `explainers/00_preprocessing.md` for
# the page-by-page mapping to the Quant Bible.
