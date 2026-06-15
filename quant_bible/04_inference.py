# %% [markdown]
# # Module 4 - Statistical inference & principled thresholds
#
# **Bible anchor:** SS3.1 *LLN and CLT* (pp. 10-11) and SS3.2 *Confidence Intervals*
# (p. 11, incl. the Bernoulli bound `p(1-p) <= 1/4`). SS4.3 *Regressions* (pp. 16-17):
# the **z-score / t-test** for a single coefficient and the **F-statistic** for a
# *group* - the crucial point that a group can be jointly significant when no
# member is individually. That is exactly FERA's gating problem.
#
# **Goal.** Replace magic-number thresholds with statistics: CLT-justified z-score
# flags, CLT confidence intervals, a Bernoulli flag-rate sanity bound, and a
# block-level F-style joint gate over adjacent tenors.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import fera_common as fc

warnings.filterwarnings("ignore")
FIGS = "figs"

# %% [markdown]
# ## 1. From magic numbers to CLT-justified z-scores
#
# The CLT (pp. 10-11) says a standardized statistic is asymptotically `N(0,1)`,
# so a flag threshold should be a **quantile of the normal**, not a hand-tuned
# constant. For a one-sided false-positive rate `alpha`, flag when `z > q_{1-alpha}`.

# %%
for alpha in (0.05, 0.01, 0.0027):
    print(f"alpha={alpha:.4f}  ->  one-sided z-threshold = {stats.norm.ppf(1 - alpha):.2f}")
Z_THRESH = stats.norm.ppf(1 - 0.0027)   # the usual '3-sigma' ~ 0.27% FPR
print(f"\nWe adopt the 3-sigma rule: z>{Z_THRESH:.2f} (FPR ~ 0.27%).")

# Standardize the Module-2 PCA residual and the Module-3 breakdown to z-units.
pca_z = {m: fc.robust_zscore(fc.pca_shape_score(m, k=3)) for m in fc.MARKETS}
R = fc.aligned_front_returns(n=1)
calm_corr = fc.split_calm(R)[0].corr()
pairs = [("THE", "TTF"), ("THE", "JKM"), ("TTF", "JKM")]
baseline = pd.Series({f"{a}-{b}": calm_corr.loc[a, b] for a, b in pairs})
roll63 = pd.DataFrame({f"{a}-{b}": R[a].rolling(63).corr(R[b]) for a, b in pairs})
cmsi = (roll63 - baseline).abs().mean(axis=1)
cmsi_z = fc.robust_zscore(cmsi.dropna())

print("\nFlag rates at z>3:")
print("  PCA shape  (THE):", round((pca_z['THE'] > Z_THRESH).mean(), 4))
print("  CMSI breakdown :", round((cmsi_z > Z_THRESH).mean(), 4))

# %% [markdown]
# ## 2. CLT confidence intervals for the daily mean log-return (p. 11)
#
# Let `m_t` be the daily mean log-return across tenors (the whole-curve move on
# day `t`). Under the calm regime the CLT says `m_t` is approximately
# `Normal(mu_c, sigma_c^2)`, with `mu_c, sigma_c` estimated on the calm window.
# The `(1 - alpha)` CLT interval `mu_c +/- q * sigma_c` is the band of *normal*
# daily moves; we **flag dates that fall outside it**. This replaces "flag if the
# price jumped more than X" with a calibrated band.
#
# (We deliberately do *not* use `sigma/sqrt(35)`: the 35 tenors are ~0.99
# correlated, so they are nowhere near 35 independent samples - treating them as
# such would collapse the band and over-flag. The honest n is the calm sample
# used to estimate the daily-move distribution.)

# %%
def daily_move_band(market, alpha=0.0027):
    m = fc.log_returns(fc.curve_matrix(market)).mean(axis=1)
    calm, _ = fc.split_calm(m.to_frame("m"))
    mu_c, sd_c = calm["m"].mean(), calm["m"].std()
    q = stats.norm.ppf(1 - alpha / 2)
    lo, hi = mu_c - q * sd_c, mu_c + q * sd_c
    flag = (m < lo) | (m > hi)
    return m, mu_c, sd_c, lo, hi, flag

m, mu_c, sd_c, lo, hi, ci_flag = daily_move_band("THE")
print(f"THE: calm daily-move mu={mu_c:.2e}, sigma={sd_c:.4f}; "
      f"{int(ci_flag.sum())} of {len(ci_flag)} dates outside the 3-sigma CLT band ({ci_flag.mean()*100:.1f}%)")

fig, ax = plt.subplots(figsize=(13, 4.5))
ax.plot(m.index, m.values, lw=0.6, color="steelblue", label="daily mean log-return m_t")
ax.axhspan(lo, hi, alpha=0.18, color="green", label="calm 3-sigma CLT band")
ax.scatter(m.index[ci_flag], m.values[ci_flag], s=9, color="red", zorder=3, label="outside band")
ax.axhline(mu_c, color="k", lw=0.6)
fc.shade_stress(ax)
ax.set_ylabel("mean log-return (THE)")
ax.set_title("CLT confidence band on the daily mean curve move (p. 11)")
ax.legend(ncol=3, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(f"{FIGS}/04_clt_ci.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Bernoulli `p(1-p) <= 1/4` sanity bound on the flag rate (p. 11)
#
# A flag is a Bernoulli trial. Over `n` cells the realized flag rate has, by the
# `p(1-p) <= 1/4` bound, a **worst-case** standard error of `1/(2*sqrt(n))`, so a
# 95% band around a target FPR `alpha` is `alpha +/- 1.96/(2*sqrt(n))`. If the
# detector flags far above this band, the threshold - not the market - is the
# problem. This is the quantitative version of Module 1's "85% naive flag rate".

# %%
def bernoulli_band(alpha, n, z=1.96):
    half = z / (2 * np.sqrt(n))     # worst-case half-width via p(1-p)<=1/4
    return max(alpha - half, 0.0), alpha + half

n_cells = sum(len(pca_z[m]) for m in fc.MARKETS)
target = 0.0027
lo_b, hi_b = bernoulli_band(target, n_cells)
naive_rate = np.mean([(fc.calm_zscore(fc.pca_shape_score(m, 3)) > Z_THRESH).mean() for m in fc.MARKETS])
robust_rate = np.mean([(pca_z[m] > Z_THRESH).mean() for m in fc.MARKETS])
print(f"n = {n_cells} cells; target FPR alpha = {target:.4f}")
print(f"Bernoulli 95% admissible flag-rate band: [{lo_b:.4f}, {hi_b:.4f}]")
print(f"  naive calm-window z>3 flag rate  = {naive_rate:.4f}  -> {'OUTSIDE -> threshold broken' if naive_rate>hi_b else 'ok'}")
print(f"  robust z>3 flag rate             = {robust_rate:.4f}  -> {'OUTSIDE' if robust_rate>hi_b else 'within plausible range'}")

# %% [markdown]
# ## 4. F-style joint gate over a tenor block (pp. 16-17)
#
# The t-test asks "is *this* tenor anomalous?"; the F-test asks "is the *block*
# jointly anomalous?" - and a block can be jointly significant when **no single
# tenor crosses its own threshold** (pp. 16-17). The multivariate version of the
# F-statistic for a *group* is **Hotelling's `T^2`**: with the calm block mean
# `mu` and calm covariance `Sigma`, the Mahalanobis distance
# `D^2_t = (r_t - mu)' Sigma^-1 (r_t - mu)` rescales to an `F`,
# `F = (n - p)/((n-1)p) * D^2 ~ F(p, n-p)`. Using `Sigma` (not just per-tenor
# sigmas) is what makes the test see an unusual *joint pattern* rather than just
# big marginal moves. This drives a **block-level gate** instead of per-tenor flags.

# %%
def block_hotelling(market, block=None, alpha=0.05):
    if block is None:
        block = [f"M{i}" for i in range(1, 7)]
    Rm = fc.log_returns(fc.curve_matrix(market))
    calm, _ = fc.split_calm(Rm[block])
    mu = calm.mean().values
    Sigma = np.cov(calm.values, rowvar=False)
    Sinv = np.linalg.inv(Sigma)
    n, p = len(calm), len(block)
    dev = Rm[block].values - mu
    D2 = np.einsum("ij,jk,ik->i", dev, Sinv, dev)
    F = (n - p) / ((n - 1) * p) * D2
    max_abs_z = np.abs(dev / calm.std().values).max(axis=1)
    F_crit = stats.f.ppf(1 - alpha, p, n - p)
    return pd.DataFrame({"F": F, "max_abs_z": max_abs_z}, index=Rm.index), F_crit

bf, F_crit = block_hotelling("THE")
print(f"Hotelling F critical @5% = {F_crit:.2f}; block-jointly-anomalous flag rate = "
      f"{(bf['F'] > F_crit).mean()*100:.1f}%")

# the interesting cells: block jointly significant though NO single tenor crosses |z|>2
joint_only = bf[(bf["F"] > F_crit) & (bf["max_abs_z"] < 2.0)]
print(f"\nDates where the front block is JOINTLY anomalous (F>{F_crit:.2f}) but no single "
      f"tenor has |z|>2: {len(joint_only)}  ({len(joint_only)/len(bf)*100:.1f}%)")
print(joint_only.sort_values("F", ascending=False).head(8).round(2).assign(
    date=lambda d: d.index.date).to_string())

# %%
fig, ax = plt.subplots(figsize=(13, 4.5))
ax.scatter(bf["max_abs_z"], bf["F"], s=6, alpha=0.4)
ax.scatter(joint_only["max_abs_z"], joint_only["F"], s=14, color="red",
           label="joint-only (F sig., no single tenor sig.)")
ax.axhline(F_crit, color="k", ls="--", lw=1, label=f"F crit = {F_crit:.2f}")
ax.axvline(2.0, color="grey", ls=":", lw=1, label="single-tenor |z|=2")
ax.set_xlabel("max |z| across front tenors (t-test view)")
ax.set_ylabel("block F-statistic (F-test view)")
ax.set_title("t vs F: the red region is gateable only by the block F-test (pp. 16-17)")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{FIGS}/04_t_vs_f.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Summary
# * z-score flags are set from **CLT quantiles**, not magic numbers.
# * **CLT confidence intervals** on the daily mean move give a per-date
#   significance flag that lines up with the stress windows.
# * The **Bernoulli `p(1-p)<=1/4`** band quantifies a plausible flag rate and
#   exposes the broken naive threshold (Module 1 cross-check).
# * The **block F-test** gates jointly-anomalous tenor blocks that per-tenor
#   t-tests miss - the principled version of FERA's gating fix.
#
# See `explainers/04_inference.md`.
