# %% [markdown]
# # Module 2 - PCA from first principles = the shape detector  (centerpiece)
#
# **Bible anchor:** SS4.4 *Dimensionality Reduction* (pp. 18-20): the SVD
# `X = U D V^T`, principal components `z_1 = X v_1` with variances from `D^2`,
# **ridge shrinks the last PCs**, **PCR truncates them**. SS4.5 (p. 21) robustness
# ("double the data -> identical PCs"). Bias-variance framing SS4.1-4.2 (pp. 12-15).
#
# **Goal.** Re-derive FERA's PCA shape detector with the book's exact linear
# algebra. PC1/PC2/PC3 turn out to be **level / slope / curvature** - the classic
# forward-curve decomposition - and the **k-PC reconstruction error is the
# shape-anomaly score**. We fit on the calm window and score out-of-sample.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import fera_common as fc

warnings.filterwarnings("ignore")
FIGS = "figs"
np.set_printoptions(precision=3, suppress=True)

# %% [markdown]
# ## 1. Set up: log-levels, centered + scaled on the calm window
#
# We work with **log-levels** of the curve (the lognormal argument from Module 0)
# and standardize each tenor using the **calm-window** mean/std only - we must not
# let the stress events leak into the basis we are using to detect them.

# %%
def standardized(market):
    """log-levels standardized by calm-window mean/std; returns (Z_all, Z_calm, mu, sd)."""
    L = np.log(fc.curve_matrix(market))
    Lc, _ = fc.split_calm(L)
    mu, sd = Lc.mean(0), Lc.std(0)
    Z = (L - mu) / sd
    Zc, _ = fc.split_calm(Z)
    return Z, Zc, mu, sd

Z, Zc, mu, sd = standardized("THE")
print("THE: full standardized matrix", Z.shape, "| calm fit matrix", Zc.shape)

# %% [markdown]
# ## 2. SVD and the level / slope / curvature decomposition
#
# `Z_calm = U D V^T`. The columns of `V` are the right-singular vectors; the
# principal components are `z_i = Z v_i`, with sample variance proportional to
# `d_i^2`. The identity `Z^T Z = V D^2 V^T` (Bible p. 18) is verified below.

# %%
def svd_basis(Zc):
    U, D, Vt = np.linalg.svd(Zc.values, full_matrices=False)
    V = Vt.T
    evr = D**2 / np.sum(D**2)
    return V, D, evr

V, D, evr = svd_basis(Zc)

# verify Z^T Z = V D^2 V^T (p.18)
recon = V @ np.diag(D**2) @ V.T
print("max|Z^T Z - V D^2 V^T| =", np.abs(Zc.values.T @ Zc.values - recon).max())
print("variance explained, first 5 PCs:", evr[:5].round(3))
print("cumulative:", np.cumsum(evr[:5]).round(3))

# %%
tenor_x = np.arange(1, 36)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
labels = ["PC1 ~ level", "PC2 ~ slope", "PC3 ~ curvature"]
for i, lab in enumerate(labels):
    v = V[:, i]
    if v[np.argmax(np.abs(v))] < 0:   # sign convention for readability
        v = -v
    axes[0].plot(tenor_x, v, "o-", ms=3, label=f"{lab}  ({evr[i]*100:.1f}%)")
axes[0].axhline(0, color="k", lw=0.6)
axes[0].set_xlabel("tenor (month offset)")
axes[0].set_ylabel("loading")
axes[0].set_title("First 3 right-singular vectors of THE (Bible pp. 18-19)")
axes[0].legend()

axes[1].bar(np.arange(1, 11), evr[:10] * 100)
axes[1].set_xlabel("principal component")
axes[1].set_ylabel("% variance explained")
axes[1].set_title(f"Variance explained (PC1 = {evr[0]*100:.1f}%, gas curves are level-dominated)")
fig.tight_layout()
fig.savefig(f"{FIGS}/02_level_slope_curvature.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# As expected for a forward curve: **PC1 is a roughly flat, all-positive loading
# (a parallel *level* shift)**, **PC2 changes sign from front to back (a *slope*
# tilt)**, and **PC3 is U-shaped (a *curvature* / belly move)**. PC1 alone
# captures the large majority of variance - gas curves move mostly in level.

# %% [markdown]
# ## 3. The reconstruction-error anomaly score
#
# Project each day's standardized curve onto the first `k` PCs and reconstruct:
# `z_hat_k = z V_k V_k^T`. The residual norm `||z - z_hat_k||` is the **PCA
# shape-anomaly score** - how much of today's curve shape lives *outside* the
# k-dimensional subspace the calm market lived in. Basis fit on calm only; scored
# on every date.

# %%
def recon_error(Z, V, k):
    Vk = V[:, :k]
    P = Vk @ Vk.T                       # projector onto first k PCs
    resid = Z.values - Z.values @ P
    return pd.Series(np.linalg.norm(resid, axis=1), index=Z.index)

scores = {k: recon_error(Z, V, k) for k in (1, 2, 3)}

fig, ax = plt.subplots(figsize=(13, 4.5))
for k in (1, 2, 3):
    ax.plot(scores[k].index, scores[k].values, lw=0.9, label=f"k={k} PCs")
fc.shade_stress(ax)
ax.axvline(fc.CALM_END, color="green", ls=":", lw=1)
ax.set_ylabel("reconstruction error  ||z - z_hat_k||")
ax.set_title("THE: PCA shape-anomaly score (basis fit on calm window; stress windows shaded)")
handles, lbls = ax.get_legend_handles_labels()
ax.legend(handles, lbls, ncol=3, fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(f"{FIGS}/02_recon_error_THE.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# The k=3 residual spikes line up with the named stress windows (invasion,
# autumn-2022 spike, Nord Stream): on those days the curve took a *shape* the
# calm 3-factor subspace cannot express. We tabulate the top-scoring days.

# %%
top = scores[3].sort_values(ascending=False).head(10)
print("Top-10 THE shape-anomaly days (k=3):")
print(top.to_frame("recon_err").assign(date=lambda d: d.index.date).to_string())

# %% [markdown]
# ## 4. Ridge (soft) vs PCR (hard) on the same PC spectrum (pp. 19-20)
#
# Both act on the principal components. **PCR hard-truncates**: keep the first M,
# drop the rest (a step function in PC index - this is what FERA's detector does).
# **Ridge proportionally shrinks**: PC `i` is multiplied by `d_i^2 / (d_i^2 + lam)`,
# so the *last* (low-variance) PCs are shrunk most but none are fully dropped. We
# plot the two filter profiles on THE's actual singular spectrum.

# %%
fig, ax = plt.subplots(figsize=(9, 4.5))
pcs = np.arange(1, len(D) + 1)
for lam in (1.0, 10.0, 100.0):
    shrink = D**2 / (D**2 + lam)
    ax.plot(pcs, shrink, "o-", ms=3, label=f"ridge shrink, lambda={lam:g}")
pcr = (pcs <= 3).astype(float)
ax.step(pcs, pcr, where="mid", color="k", lw=2, label="PCR truncation (M=3)")
ax.set_xlabel("principal component (high -> low variance)")
ax.set_ylabel("multiplier applied to PC")
ax.set_title("Ridge = proportional shrinkage of trailing PCs vs PCR = hard truncation (pp. 19-20)")
ax.legend()
fig.tight_layout()
fig.savefig(f"{FIGS}/02_ridge_vs_pcr.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5. Robustness: "double the data -> identical PCs" (p. 21) made empirical
#
# The p. 21 brainteaser: duplicating every observation leaves the least-squares
# betas (and, here, the PCA basis) unchanged, because `X^T X` just doubles. We
# re-run the SVD on a row-duplicated calm matrix and confirm the explained-
# variance vector is identical and each singular vector is identical up to sign.

# %%
Zc_dup = pd.concat([Zc, Zc], axis=0)
V2, D2, evr2 = svd_basis(Zc_dup)
align = np.abs((V[:, :5] * V2[:, :5]).sum(0))   # |cos| between matching PCs ~ 1
print("max |EVR - EVR_doubled| over all PCs:", np.abs(evr - evr2).max())
print("|alignment| of first 5 PCs (1.0 = identical up to sign):", align.round(6))
print("singular values scale by sqrt(2):", (D2[:5] / D[:5]).round(4))

# %% [markdown]
# Explained variance is bit-identical, the singular *vectors* match up to sign
# (alignment ~ 1.0), and the singular *values* scale by exactly `sqrt(2)` (since
# `Z^T Z` doubled) - leaving the basis, and therefore the detector, unchanged.
#
# ## Summary
# * SVD recovers **level/slope/curvature** with PC1 dominating, exactly as theory
#   predicts for a forward curve.
# * The **k-PC reconstruction error** is a principled shape-anomaly score and it
#   fires on the labelled stress windows.
# * Ridge vs PCR is one spectrum filtered two ways - soft vs hard.
# * The p. 21 robustness result holds numerically.
#
# See `explainers/02_pca_shape.md` for the page-by-page mapping.
