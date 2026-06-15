# %% [markdown]
# # Module 6 - figure generator: the bias-variance map of FERA's detectors
#
# Produces `figs/06_bias_variance_map.png` for `06_synthesis.md`. Each detector is
# placed on the bias (x) / variance (y) plane per Quant Bible pp. 12-15, with the
# total-error contours `bias^2 + variance` (pp. 18-20) drawn underneath.

# %%
import matplotlib.pyplot as plt
import numpy as np

FIGS = "figs"

# (bias, variance) coordinates on a 0..1 qualitative scale, from SS4.1-4.2 theory.
detectors = {
    "1-NN (reference,\nlowest bias)": (0.05, 0.95, "grey"),
    "Isolation Forest\n(NN-like, p.12-13)": (0.20, 0.82, "tab:red"),
    "Autoencoder CAE /\nConv1d (high df, p.15)": (0.30, 0.70, "tab:purple"),
    "PCA reconstruction\n(structured, pp.18-20)": (0.62, 0.30, "tab:blue"),
    "PCR / linear\n(hard truncation)": (0.80, 0.16, "tab:green"),
    "OWA ensemble\n(variance-for-stability)": (0.48, 0.34, "black"),
}

fig, ax = plt.subplots(figsize=(9.5, 7))

# total-error contours: bias^2 + variance
b = np.linspace(0, 1, 200)
v = np.linspace(0, 1, 200)
B, V = np.meshgrid(b, v)
TE = B**2 + V
cs = ax.contourf(B, V, TE, levels=20, cmap="YlOrRd", alpha=0.35)
cl = ax.contour(B, V, TE, levels=[0.4, 0.6, 0.8, 1.0], colors="grey", linewidths=0.8)
ax.clabel(cl, fmt="total err=%.1f", fontsize=7)

for name, (bias, var, color) in detectors.items():
    big = name.startswith("OWA")
    ax.scatter(bias, var, s=320 if big else 200, color=color,
               edgecolor="black", zorder=5, marker="*" if big else "o")
    ax.annotate(name, (bias, var), textcoords="offset points",
                xytext=(10, 8), fontsize=8.5, fontweight="bold" if big else "normal")

ax.set_xlabel("bias  (model assumptions / structure)  ->")
ax.set_ylabel("variance  (sensitivity to data)  ->")
ax.set_title("FERA detectors on the bias-variance plane (Quant Bible pp. 12-15);\n"
             "background = total error bias^2 + variance (pp. 18-20)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
fig.colorbar(cs, ax=ax, label="total error")
fig.tight_layout()
fig.savefig(f"{FIGS}/06_bias_variance_map.png", dpi=120, bbox_inches="tight")
plt.show()
print("wrote figs/06_bias_variance_map.png")
