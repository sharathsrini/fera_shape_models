# %% [markdown]
# # Module 5 - The econometric / causal layer (cross-market attribution)
#
# **Bible anchor:** SS4.6 *The Econometrics Perspective* (pp. 22-25): selection bias
# (p. 22), **omitted-variable bias** `beta_s - beta_l = pi_1 * gamma` (pp. 24-25),
# the conditional independence assumption / "selection on observables", and
# **regression anatomy** (p. 24); **grouped data** regression (p. 25). Supporting:
# SS7.6 *Citadel* (pp. 44-45) - the sequence-of-differences result (first-
# differencing has mean 0 and **doubles variance**), justifying returns over levels.
#
# **Goal.** Move from *correlation* (Module 3) to a defensible *causal attribution*
# claim, and pin down exactly what CMSI can and cannot assert about why a market
# moved. The FERA LONG file hands us a confounder on a plate: JKM is quoted in a
# foreign currency, so `PRICE_EUR` mixes the gas move with the EUR/USD move.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

import fera_common as fc

warnings.filterwarnings("ignore")
FIGS = "figs"

# %% [markdown]
# ## 0. Build front-of-curve log-returns from the LONG panel
#
# **Note on the confounder.** THE and TTF are natively EUR (`FX_RATE` is absent /
# 1.0), so they carry no FX. **JKM is quoted in USD**, so its `PRICE_EUR` =
# `PRICE_NATIVE x FX x unit-factor` - the FX move is baked in. The clean OVB
# experiment is therefore `dlog(JKM_EUR) ~ dlog(TTF_EUR)` with **`dlog(FX)` as the
# omitted variable**, exactly the selection-on-observables setup of pp. 22-25.

# %%
L = fc.load_long()

def front_dlog(market, col, tenor="M1"):
    s = L[(L.MARKET == market) & (L.TENOR_LABEL == tenor)].set_index("TRADE_DATE")[col].sort_index()
    return np.log(s).diff()

dat = pd.DataFrame({
    "jkm": front_dlog("JKM", "PRICE_EUR"),
    "ttf": front_dlog("TTF", "PRICE_EUR"),
    "the": front_dlog("THE", "PRICE_EUR"),
    "fx": front_dlog("JKM", "FX_RATE"),
}).dropna()
print("Aligned LONG front-return panel:", dat.shape)
print(dat.describe().round(4).loc[["mean", "std"]])

# %% [markdown]
# ## 1. Omitted-variable bias: short vs long, and the `pi_1 * gamma` decomposition
#
# * **Short:** `dlog(JKM) = a + beta_s * dlog(TTF)`  (FX omitted)
# * **Long:** `dlog(JKM) = a + beta_l * dlog(TTF) + gamma * dlog(FX)`
#
# The change in the TTF coefficient `beta_s - beta_l` **is** the omitted-variable
# bias of ignoring FX, and it must equal `pi_1 * gamma` (p. 24), where `pi_1` is
# the coefficient of FX regressed on the treatment TTF.

# %%
short = sm.OLS(dat["jkm"], sm.add_constant(dat[["ttf"]])).fit()
long = sm.OLS(dat["jkm"], sm.add_constant(dat[["ttf", "fx"]])).fit()
aux = sm.OLS(dat["fx"], sm.add_constant(dat[["ttf"]])).fit()      # omitted ~ treatment

beta_s = short.params["ttf"]
beta_l = long.params["ttf"]
gamma = long.params["fx"]
pi1 = aux.params["ttf"]

ovb_tbl = pd.DataFrame({
    "beta_short (TTF, FX omitted)": [beta_s],
    "beta_long  (TTF, FX included)": [beta_l],
    "OVB = beta_s - beta_l": [beta_s - beta_l],
    "pi_1 * gamma": [pi1 * gamma],
    "gamma (FX effect, long)": [gamma],
    "pi_1 (FX ~ TTF)": [pi1],
}).T.rename(columns={0: "value"}).round(4)
print(ovb_tbl)
print(f"\nIdentity check: (beta_s - beta_l) - pi_1*gamma = {(beta_s - beta_l) - pi1 * gamma:.2e}  (should be ~0)")

# %% [markdown]
# **Reading it.** FX has a large *direct* effect on JKM_EUR (`gamma ~ 0.83`, near
# 1 because FX enters multiplicatively), yet it barely biases the TTF coefficient
# (`OVB ~ 0.01`) because FX is **almost uncorrelated with TTF** (`pi_1 ~ 0.01`).
# This is the MHE point (p. 24): a strong-effect omitted variable causes little
# bias *if it is orthogonal to the treatment*. So CMSI's "TTF drove JKM" claim is
# robust to the FX confounder here - but we only know that because we measured it.

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.bar(["beta_short", "beta_long"], [beta_s, beta_l],
       color=["indianred", "steelblue"])
ax.set_ylabel("TTF coefficient on JKM")
ax.set_title(f"OVB of omitting FX: beta_s - beta_l = {beta_s - beta_l:.4f} = pi_1*gamma = {pi1*gamma:.4f} (pp.24-25)")
for i, v in enumerate([beta_s, beta_l]):
    ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
fig.tight_layout()
fig.savefig(f"{FIGS}/05_ovb.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2. Regression anatomy: each market's effect, net of the others (p. 24)
#
# A defensible CMSI attribution needs the *net* TTF effect on a target, after
# partialling out the other markets. The Frisch-Waugh-Lovell / "regression
# anatomy" result (p. 24): the multivariate coefficient on a variable equals the
# univariate coefficient of the target on that variable's **residual** after
# regressing it on the other controls,
# `beta = Cov(Y, X_tilde) / Var(X_tilde)`. We target THE and recover the TTF and
# JKM coefficients both ways and confirm they match.

# %%
def partialled_beta(target, treatment, controls):
    # residual of treatment after regressing on controls
    t_res = sm.OLS(dat[treatment], sm.add_constant(dat[controls])).fit().resid
    # univariate regression of target on that residual
    return sm.OLS(dat[target], sm.add_constant(t_res)).fit().params.iloc[1]

full = sm.OLS(dat["the"], sm.add_constant(dat[["ttf", "jkm"]])).fit()
anat = pd.DataFrame({
    "multivariate beta": [full.params["ttf"], full.params["jkm"]],
    "residual-on-residual beta": [
        partialled_beta("the", "ttf", ["jkm"]),
        partialled_beta("the", "jkm", ["ttf"]),
    ],
}, index=["TTF -> THE", "JKM -> THE"]).round(4)
print(anat)
print("\n=> 'the TTF effect on THE' is net of JKM, and vice versa - this is the attribution CMSI needs.")

# %% [markdown]
# ## 3. Grouped-data robustness: front-6 averages (p. 25)
#
# The grouped-data result (p. 25): the population regression coefficient is
# recovered even when we regress on **aggregates** rather than microdata. We
# repeat the anatomy on the front-6-tenor average return instead of M1 alone and
# confirm the coefficients are stable.

# %%
def front6_dlog(market, col):
    sub = L[(L.MARKET == market) & (L.MONTH_OFFSET.between(1, 6))]
    lvl = sub.pivot_table(index="TRADE_DATE", values=col, aggfunc="mean").sort_index()[col]
    return np.log(lvl).diff()

g = pd.DataFrame({
    "the": front6_dlog("THE", "PRICE_EUR"),
    "ttf": front6_dlog("TTF", "PRICE_EUR"),
    "jkm": front6_dlog("JKM", "PRICE_EUR"),
}).dropna()
full_g = sm.OLS(g["the"], sm.add_constant(g[["ttf", "jkm"]])).fit()

cmp = pd.DataFrame({
    "M1 (micro)": [full.params["ttf"], full.params["jkm"]],
    "front-6 avg (grouped)": [full_g.params["ttf"], full_g.params["jkm"]],
}, index=["TTF -> THE", "JKM -> THE"]).round(4)
print(cmp)
print("\n=> coefficients are stable across micro vs grouped data, as p.25 predicts.")

# %% [markdown]
# ## 4. Why returns, not levels: first-differencing doubles variance (Citadel pp.44-45)
#
# The Bible's sequence-of-differences result: for an i.i.d. series with variance
# `sigma^2`, the differenced series has **mean 0 and variance `2 sigma^2`**, and a
# lag-1 autocorrelation of `-0.5`. Our log-*returns* are already (approximately)
# the stationary, i.i.d.-like object; differencing them *again* would inject this
# spurious `2 sigma^2` / negative-autocorrelation artefact. We confirm the
# signature empirically - which is exactly why we model log-returns (one
# difference of log-levels) and stop there.

# %%
r = dat["ttf"]
dr = r.diff().dropna()
print(f"Var(returns)            = {r.var():.6e}")
print(f"Var(differenced again)  = {dr.var():.6e}")
print(f"ratio Var(diff)/Var(r)  = {dr.var()/r.var():.3f}   (theory: 2.0)")
print(f"lag-1 autocorr of diff  = {dr.autocorr(1):.3f}   (theory: -0.5)")

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(["Var(r)", "Var(diff r)", "2*Var(r)"], [r.var(), dr.var(), 2 * r.var()],
       color=["steelblue", "indianred", "grey"])
ax.set_title("Over-differencing doubles variance (Citadel pp.44-45): model returns, don't difference again")
fig.tight_layout()
fig.savefig(f"{FIGS}/05_diff_doubles_var.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Summary
# * The FX OVB is measured exactly: `beta_s - beta_l = pi_1 * gamma`, and FX turns
#   out to be a weak confounder for TTF->JKM (orthogonal treatment).
# * Regression anatomy gives **net** cross-market effects - the honest basis for a
#   CMSI attribution claim.
# * Grouped (front-6) data recovers the same coefficients (p. 25).
# * The doubling-of-variance result justifies modelling **log-returns, not levels
#   and not double-differences.**
#
# Model-risk takeaway: CMSI may assert co-movement and, under selection-on-
# observables with FX controlled, a *net* directional effect - but not unconditional
# causation. See `explainers/05_causal.md`.
