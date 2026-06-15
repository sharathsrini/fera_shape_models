# %% [markdown]
# # Module 1 - The base-rate reframe (precision under rarity)
#
# **Bible anchor:** SS2.1 *Conditional Probability and Bayes' Theorem* (pp. 5-6) -
# the **Ebola test**: 1% prevalence, 1% false-positive rate -> a "99% accurate"
# test still has only **50% precision**. This is the single most important
# reframe for an anomaly system and belongs at the *front* of the methodology PDF.
#
# **Goal.** Show that when true anomalies are rare, raw accuracy is the wrong
# metric: the achievable precision is capped by the base rate and the false-
# positive rate. We compute FERA's actual flag rate (z>3 on the Module-2 PCA
# residuals) and state an honest expected-precision number.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fera_common as fc

warnings.filterwarnings("ignore")
FIGS = "figs"

# %% [markdown]
# ## 1. The Ebola argument as a function
#
# Bayes' theorem (p. 5): `P(true | flagged) = P(flag|true) P(true) / P(flag)`,
# with `P(flag) = TPR * prior + FPR * (1 - prior)` by the law of total
# probability. So precision is entirely determined by `(prior, TPR, FPR)`.

# %%
def precision_ceiling(prior, tpr, fpr):
    """P(true anomaly | flagged) via Bayes. Arrays broadcast for sweeps."""
    prior, tpr, fpr = np.broadcast_arrays(prior, tpr, fpr)
    flagged = tpr * prior + fpr * (1.0 - prior)
    return np.divide(tpr * prior, flagged, out=np.zeros_like(flagged, dtype=float),
                     where=flagged > 0)

# Reproduce the exact Ebola numbers (pp. 5-6): prevalence 1%, FPR 1%, TPR 99%.
print("Ebola check  P(sick|+) =", round(float(precision_ceiling(0.01, 0.99, 0.01)), 3),
      "  (Bible p. 6 says 0.5)")

# %% [markdown]
# ## 2. FERA's actual flag rate
#
# We flag a `(date, market)` cell when its Module-2 PCA reconstruction residual
# exceeds **z > 3**. *How* we standardize matters - and it previews Module 4.
#
# **Naive calm-window z** (calibrate sigma on 2021 only): the reconstruction
# score is *non-stationary* (the whole 2022+ regime sits far above the placid
# 2021 baseline), so calm-sigma is tiny and z>3 flags almost everything. That is
# a broken threshold, not a base rate - we surface it, then fix it.

# %%
K, Z_THRESH = 3, 3.0
scores = {m: fc.pca_shape_score(m, k=K) for m in fc.MARKETS}

naive_rate = np.mean([(fc.calm_zscore(scores[m]) > Z_THRESH).mean() for m in fc.MARKETS])
print(f"Naive calm-window z>3 flag rate = {naive_rate*100:.1f}%  <- absurd; threshold is broken")

# %% [markdown]
# **Robust within-sample z** (median / MAD): appropriate for a heavy-tailed,
# non-stationary score. This gives a sensible tail flag rate, which is the `f` we
# carry into the Bayesian argument.

# %%
flags, total, per_market = 0, 0, {}
for m in fc.MARKETS:
    fl = (fc.robust_zscore(scores[m]) > Z_THRESH)
    per_market[m] = fl.mean()
    flags += int(fl.sum())
    total += len(fl)
flag_rate = flags / total
print("Robust z>3 flag rate by market:", {m: round(v, 4) for m, v in per_market.items()})
print(f"Overall FERA flag rate f = {flags}/{total} = {flag_rate:.4f}  ({flag_rate*100:.2f}% of cells)")

# %% [markdown]
# ## 3. Precision surface: a "great" detector can still have low precision
#
# Sweep the believed anomaly **base rate** (`prior` in [1%, 10%]) against the
# detector's **false-positive rate** (`fpr` in [0.5%, 5%]) at a fixed, generous
# sensitivity (`TPR = 0.9`). The contour shows how precision collapses toward the
# bottom-left (rare anomalies + non-tiny FPR) - the Ebola regime.

# %%
priors = np.linspace(0.01, 0.10, 120)
fprs = np.linspace(0.005, 0.05, 120)
PR, FP = np.meshgrid(priors, fprs)
prec = precision_ceiling(PR, 0.9, FP)

fig, ax = plt.subplots(figsize=(9, 5.5))
cf = ax.contourf(PR * 100, FP * 100, prec * 100, levels=np.arange(0, 101, 5), cmap="viridis")
cs = ax.contour(PR * 100, FP * 100, prec * 100, levels=[25, 50, 75], colors="white", linewidths=1.2)
ax.clabel(cs, fmt="%d%%")
ax.set_xlabel("anomaly base rate  prior  (%)")
ax.set_ylabel("detector false-positive rate  FPR  (%)")
ax.set_title("Achievable precision ceiling P(true | flagged), TPR = 0.9\n(Bible pp. 5-6 Ebola reframe)")
plt.colorbar(cf, ax=ax, label="precision (%)")
fig.tight_layout()
fig.savefig(f"{FIGS}/01_precision_surface.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. Honest precision statement for the methodology doc
#
# The measured flag rate `f` **is** the realized `P(flag)`, so precision follows
# directly from Bayes without having to assume an FPR:
#
# `precision = P(true | flag) = (true positives) / (all flags) = TPR * prior / f`.
#
# This also imposes a hard **consistency bound**: since `f = TPR*prior + FPR*(1-prior)
# >= TPR*prior`, a flag rate of `f` is only consistent with base rates
# `prior <= f / TPR`. In other words the flag rate caps how common true anomalies
# can plausibly be.

# %%
def precision_from_flagrate(f, prior, tpr):
    return min(tpr * prior / f, 1.0)

print(f"FERA flag rate f = {flag_rate*100:.2f}%")
print(f"Consistency bound: with TPR=0.9, base rate must be <= f/TPR = {flag_rate/0.9*100:.2f}%\n")
print(f"{'base rate':>10} {'TPR':>6} {'precision = TPR*prior/f':>24}")
for prior in (0.003, 0.005, 0.010, 0.015):
    for tpr in (0.8, 0.9):
        prec_v = precision_from_flagrate(flag_rate, prior, tpr)
        print(f"{prior*100:9.1f}% {tpr:6.2f} {prec_v*100:23.1f}%")

prec_mid = precision_from_flagrate(flag_rate, 0.005, 0.9)
print(f"\nHEADLINE: at FERA's flag rate of {flag_rate*100:.1f}%, a believed base rate of ~0.5% "
      f"and TPR=0.9 imply expected precision ~{prec_mid*100:.0f}%. Exactly as in the Ebola test "
      f"(1% prevalence, 1% FPR -> 50% precision), rarity - not accuracy - sets the ceiling, and "
      f"driving FPR/flag-rate down is the ensemble's job (Module 6).")

# %% [markdown]
# ## Summary
# * `precision_ceiling(prior, tpr, fpr)` reproduces the Ebola 50% result exactly.
# * FERA's z>3 PCA flag rate is small but, at a ~3% base rate, still implies a
#   modest precision ceiling - **accuracy is the wrong target; FPR is the lever.**
# * This motivates the ensemble (Module 6): fuse detectors to drive FPR low
#   enough that precision survives rarity.
#
# See `explainers/01_base_rate.md` for the page mapping.
