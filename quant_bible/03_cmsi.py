# %% [markdown]
# # Module 3 - Cross-market correlation = CMSI
#
# **Bible anchor:** SS2.5 *Covariance and Correlation* (p. 9, Pearson). SS5.1 (p. 27,
# Spearman rank correlation for heavy-tailed / non-ideal variables). SS7.2 *Jane
# Street* (p. 38): the **three-correlations PSD problem** - every correlation
# matrix is positive semidefinite, so `det >= 0` bounds an unknown pairwise
# correlation. That is a real validity guardrail for rolling estimates.
#
# **Goal.** Build a Cross-Market Stress Index from the THE/TTF/JKM front-of-curve
# log-returns: static + rolling correlations, Pearson vs Spearman, a
# correlation-breakdown signal, and a PSD admissibility check most ad-hoc
# correlation monitors skip.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import fera_common as fc

warnings.filterwarnings("ignore")
FIGS = "figs"

# %% [markdown]
# ## 1. Aligned front-of-curve log-returns
#
# Use the front of each curve (M1) as the market's daily move, aligned on common
# trading dates. Returns, not levels (Module 0 / Citadel pp. 44-45).

# %%
R = fc.aligned_front_returns(n=1)
print("Aligned returns:", R.shape, "| dates", R.index.min().date(), "->", R.index.max().date())
print(R.head().round(4))

# %% [markdown]
# ## 2. Static correlation: Pearson vs Spearman (pp. 9, 27)
#
# Pearson (p. 9) measures *linear* co-movement; Spearman (p. 27) measures
# *monotonic* co-movement on ranks and is robust to the heavy tails that gas
# returns notoriously have. **Divergence between the two is itself informative** -
# it flags that a few extreme co-moves are driving (or masking) the linear number.

# %%
pearson = R.corr(method="pearson")
spearman = R.corr(method="spearman")
print("Pearson:\n", pearson.round(3), "\n")
print("Spearman:\n", spearman.round(3), "\n")
print("Pearson - Spearman (divergence):\n", (pearson - spearman).round(3))

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, mat, name in zip(axes, [pearson, spearman], ["Pearson (p.9)", "Spearman (p.27)"]):
    im = ax.imshow(mat.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(3)); ax.set_xticklabels(R.columns)
    ax.set_yticks(range(3)); ax.set_yticklabels(R.columns)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{mat.values[i, j]:.2f}", ha="center", va="center")
    ax.set_title(name)
fig.colorbar(im, ax=axes, fraction=0.046, label="correlation")
fig.savefig(f"{FIGS}/03_pearson_spearman.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 3. Rolling correlation -> the CMSI breakdown signal
#
# Historically THE and TTF (both European hubs) are tightly coupled; JKM (Asian
# LNG) is looser. We track rolling pairwise correlations (21d ~ 1 month, 63d ~ 1
# quarter). **Decoupling of normally-coupled markets, or sudden over-coupling, is
# cross-market stress** - the CMSI intuition. We summarise it as the mean absolute
# deviation of the rolling correlations from their calm-window baseline.

# %%
pairs = [("THE", "TTF"), ("THE", "JKM"), ("TTF", "JKM")]
calm_corr = fc.split_calm(R)[0].corr()
print("Calm-window baseline correlations:")
for a, b in pairs:
    print(f"  {a}-{b}: {calm_corr.loc[a, b]:.3f}")

roll = {}
for win in (21, 63):
    roll[win] = pd.DataFrame(
        {f"{a}-{b}": R[a].rolling(win).corr(R[b]) for a, b in pairs}
    )

# CMSI: how far rolling correlations stray from the calm baseline
baseline = pd.Series({f"{a}-{b}": calm_corr.loc[a, b] for a, b in pairs})
cmsi = (roll[63] - baseline).abs().mean(axis=1)

fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
for col in roll[63].columns:
    axes[0].plot(roll[63].index, roll[63][col], lw=1, label=col)
for a, b in pairs:
    axes[0].axhline(calm_corr.loc[a, b], ls=":", lw=0.7, color="grey")
fc.shade_stress(axes[0])
axes[0].set_ylabel("63d rolling correlation")
axes[0].set_title("Rolling cross-market correlations (dotted = calm baseline; stress shaded)")
axes[0].legend(ncol=3, fontsize=8, loc="lower left")

axes[1].plot(cmsi.index, cmsi.values, color="firebrick", lw=1)
fc.shade_stress(axes[1])
axes[1].set_ylabel("CMSI  (mean |corr - baseline|)")
axes[1].set_title("Correlation-breakdown stress signal")
axes[1].legend(ncol=4, fontsize=7, loc="upper left")
fig.tight_layout()
fig.savefig(f"{FIGS}/03_rolling_cmsi.png", dpi=110, bbox_inches="tight")
plt.show()

print("\nTop-5 CMSI stress days:")
print(cmsi.dropna().sort_values(ascending=False).head().to_frame("cmsi").assign(
    date=lambda d: d.index.date).to_string())

# %% [markdown]
# ## 4. PSD validity guardrail (Jane Street, p. 38)
#
# **Reproduce the book's exercise.** Given `corr(X,Y)=0.9` and `corr(Y,Z)=0.8`,
# the unknown `c = corr(X,Z)` is bounded by requiring the 3x3 correlation matrix
# to be PSD, i.e. `det >= 0`. The determinant is `-c^2 + 1.44c - 0.45`, giving
# `0.46 <= c <= 0.98` (p. 38).

# %%
def corr_det(rxy, ryz, c):
    M = np.array([[1, rxy, c], [rxy, 1, ryz], [c, ryz, 1]])
    return np.linalg.det(M)

cs = np.linspace(-1, 1, 4001)
dets = np.array([corr_det(0.9, 0.8, c) for c in cs])
admissible = cs[dets >= 0]
print(f"Reproduced p.38 bound: {admissible.min():.2f} <= c <= {admissible.max():.2f}  (book: 0.46..0.98)")

# %% [markdown]
# **Apply it as a guardrail.** A correlation matrix estimated from one clean
# window is automatically PSD. The danger is *assembling* an estimate from
# mismatched pieces - e.g. taking each rolling pairwise correlation from its own
# window, or shrinking one noisy pair by hand. We check every 63d rolling 3x3
# estimate for PSD-ness, and for one window we use the det>=0 inequality to bound
# the noisiest pair from the other two and flag if the measured value is outside.

# %%
# (a) every rolling window's assembled matrix should be PSD (min eigenvalue >= 0)
def assembled_matrix(date_row):
    m = np.eye(3)
    idx = {("THE", "TTF"): (0, 1), ("THE", "JKM"): (0, 2), ("TTF", "JKM"): (1, 2)}
    for (a, b), (i, j) in idx.items():
        m[i, j] = m[j, i] = date_row[f"{a}-{b}"]
    return m

roll63 = roll[63].dropna()
min_eig = roll63.apply(lambda r: np.linalg.eigvalsh(assembled_matrix(r)).min(), axis=1)
print(f"Rolling 63d estimates: min eigenvalue over all windows = {min_eig.min():.4f} "
      f"(>=0 => all admissible: {bool(min_eig.min() >= -1e-10)})")

# (b) det>=0 bound for the noisiest pair (THE-JKM) from the other two, last window
last = roll63.iloc[-1]
r_the_ttf, r_ttf_jkm, c_meas = last["THE-TTF"], last["TTF-JKM"], last["THE-JKM"]
cs2 = np.linspace(-1, 1, 4001)
dets2 = np.array([corr_det(r_the_ttf, r_ttf_jkm, c) for c in cs2])
adm = cs2[dets2 >= 0]
print(f"\nLast 63d window: THE-TTF={r_the_ttf:.2f}, TTF-JKM={r_ttf_jkm:.2f}")
print(f"  => PSD admits THE-JKM in [{adm.min():.2f}, {adm.max():.2f}]; measured = {c_meas:.2f}; "
      f"admissible: {bool(adm.min() <= c_meas <= adm.max())}")

# %%
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(cs, dets, label="det of corr matrix (rxy=0.9, ryz=0.8)")
ax.axhline(0, color="k", lw=0.7)
ax.fill_between(cs, dets, 0, where=dets >= 0, alpha=0.25, color="green", label="PSD-admissible region")
ax.set_xlabel("c = corr(X,Z)")
ax.set_ylabel("determinant")
ax.set_title("PSD guardrail (Bible p.38): det >= 0  =>  0.46 <= corr <= 0.98")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIGS}/03_psd_bound.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Summary
# * Static Pearson vs Spearman quantify linear vs rank co-movement; their gap is
#   a heavy-tail diagnostic (p. 27).
# * Rolling correlations + deviation from the calm baseline give a
#   **correlation-breakdown CMSI** that lights up on the stress windows.
# * The PSD/`det>=0` check (p. 38) tells us when a rolling correlation estimate is
#   even *admissible* - a validity guardrail, reproduced on the book's exact
#   0.46..0.98 example.
#
# See `explainers/03_cmsi.md`.
