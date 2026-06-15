"""
fera_common.py
==============

Shared conventions for the **FERA x Quant Bible** learning-by-derivation modules.

Every module imports from here so that the *definition* of a curve matrix, a
log-return, the calm baseline window, and the named stress windows is set in
exactly one place.  This mirrors the preprocessing discipline of the Quant
Bible housing case study (pp. 26-27): encode -> normalize -> check shape ->
check correlation, once, up front.

Data
----
Two files (canonical FERA extract):

* ``FERA_ML_WIDE.csv`` : 3,890 x 39 -- one forward curve per row
  ``S_NO, TRADE_DATE, MARKET, M1 .. M36``.  Prices are EUR-normalized so they
  are comparable across markets.  Used for PCA / shape / matrix work.
* ``FERA_ML_LONG.csv`` : 139,977 x 11 -- tidy panel, one row per
  ``(TRADE_DATE, MARKET, TENOR_LABEL)`` with ``PRICE_NATIVE, PRICE_EUR,
  FX_RATE, IS_FX_FILLED``.  Used for regression / FX-confounding work.

Established facts (do not re-discover):

* Markets ``THE, TTF, JKM``; dates 2021-01-04 -> 2026-01-30.
* ``M1 .. M35`` are fully populated; **all 63 NaNs live in M36**.  We default
  to M1..M35 and handle M36 explicitly only when a module needs it.
* M1 price *levels* are right-skewed (skew ~2.3 for THE/TTF, ~1.6 for JKM);
  ``log(level)`` skew drops to ~0.9 -> working in **log-returns** is justified,
  matching the lognormal argument in the housing case (Bible p. 26).
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

MARKETS = ["THE", "TTF", "JKM"]

#: Default working tenors.  M36 is excluded because every NaN in the WIDE file
#: lives there; modules that need the 36-month point interpolate it explicitly.
TENORS = [f"M{i}" for i in range(1, 36)]          # M1 .. M35
ALL_TENORS = [f"M{i}" for i in range(1, 37)]      # M1 .. M36

#: Calm training window -- pre-invasion, before any of the stress events we are
#: trying to detect.  Detectors (PCA basis, correlation baseline, residual
#: sigma) are FIT here and SCORED out-of-sample everywhere else.
CALM_START = pd.Timestamp("2021-01-01")
CALM_END = pd.Timestamp("2021-09-30")

#: Informal validation labels -- known cross-market stress episodes.
STRESS_WINDOWS = {
    "Russia/Ukraine invasion": ("2022-02-01", "2022-03-31"),
    "Nord Stream": ("2022-09-01", "2022-09-30"),
    "2022 autumn TTF spike": ("2022-08-01", "2022-10-31"),
    "2023-24 JKM/Hormuz": ("2023-10-01", "2024-02-29"),
}


# --------------------------------------------------------------------------- #
# Data location + loading
# --------------------------------------------------------------------------- #

_WIDE_NAMES = ["FERA_ML_WIDE.csv", "ml_wide.csv"]
_LONG_NAMES = ["FERA_ML_LONG.csv", "ml_long.csv"]


def _find(names):
    """Locate a data file by trying candidate names in cwd, this file's
    directory, and its parent (the repo root)."""
    here = os.path.dirname(os.path.abspath(__file__))
    search = [os.getcwd(), here, os.path.dirname(here)]
    for d in search:
        for n in names:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return p
    raise FileNotFoundError(
        f"Could not find any of {names} in {search}. "
        "Place FERA_ML_WIDE.csv / FERA_ML_LONG.csv in the repo root."
    )


@lru_cache(maxsize=1)
def load_wide() -> pd.DataFrame:
    """Load the WIDE forward-curve file with TRADE_DATE parsed and sorted."""
    df = pd.read_csv(_find(_WIDE_NAMES))
    df["TRADE_DATE"] = pd.to_datetime(df["TRADE_DATE"])
    return df.sort_values(["MARKET", "TRADE_DATE"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def load_long() -> pd.DataFrame:
    """Load the LONG tidy panel with TRADE_DATE parsed."""
    df = pd.read_csv(_find(_LONG_NAMES))
    df["TRADE_DATE"] = pd.to_datetime(df["TRADE_DATE"])
    return df.sort_values(["MARKET", "TENOR_LABEL", "TRADE_DATE"]).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Curve matrices  (Module 0 -> everywhere)
# --------------------------------------------------------------------------- #

def curve_matrix(market: str, tenors=None, interpolate_m36: bool = False) -> pd.DataFrame:
    """Return the price-level curve matrix ``X`` for one market.

    Rows are ``TRADE_DATE`` (sorted, set as the index), columns are tenors
    ``M1..M35`` (the default).  Values are EUR-normalized forward prices.

    Parameters
    ----------
    market : one of ``MARKETS``.
    tenors : column subset; defaults to :data:`TENORS` (M1..M35).
    interpolate_m36 : if True, append an M36 column linearly extrapolated from
        the M34->M35 slope (documented choice for modules that need 36 points).
    """
    if tenors is None:
        tenors = list(TENORS)
    w = load_wide()
    sub = w[w["MARKET"] == market].set_index("TRADE_DATE")
    X = sub[tenors].astype(float).sort_index()
    if interpolate_m36 and "M36" not in X.columns:
        X = X.copy()
        X["M36"] = X["M35"] + (X["M35"] - X["M34"])
    return X


def log_returns(X: pd.DataFrame) -> pd.DataFrame:
    """Day-over-day log-returns per tenor: ``R = log(X).diff().dropna()``.

    Returns (not levels) are the right object for correlation/inference: the
    Bible's "sequence of differences" result (Citadel, pp. 44-45) shows first
    differencing centers the series at mean 0, and price *levels* are
    non-stationary and heavy-tailed.
    """
    return np.log(X).diff().dropna(how="all")


def front_series(market: str, n: int = 1, as_log_return: bool = True) -> pd.Series:
    """A single per-market time series: the average of the front ``n`` tenors.

    With ``n=1`` this is just M1.  With ``as_log_return=True`` (default) it is
    the day-over-day log-return of that front-of-curve level.
    """
    cols = [f"M{i}" for i in range(1, n + 1)]
    X = curve_matrix(market, tenors=cols)
    level = X.mean(axis=1)
    if as_log_return:
        return np.log(level).diff().dropna()
    return level


def aligned_front_returns(markets=None, n: int = 1) -> pd.DataFrame:
    """Front-of-curve log-returns for several markets, aligned on common dates.

    Columns are market names; index is the set of dates present for *all*
    requested markets.  This is the input to the cross-market correlation work
    (Module 3) and the causal OVB work (Module 5).
    """
    if markets is None:
        markets = MARKETS
    cols = {m: front_series(m, n=n, as_log_return=True) for m in markets}
    return pd.DataFrame(cols).dropna()


# --------------------------------------------------------------------------- #
# PCA shape-anomaly score  (Module 2, reused by Modules 1 and 4)
# --------------------------------------------------------------------------- #

def pca_shape_score(market: str, k: int = 3) -> pd.Series:
    """k-PC reconstruction-error shape-anomaly score for one market.

    Works in standardized log-levels.  The mean/std *and* the PCA basis ``V``
    are fit on the calm window only (:func:`split_calm`); every date is then
    scored out-of-sample by the residual norm ``||z - z V_k V_k^T||``.  This is
    the Module-2 detector, exposed here so Modules 1 and 4 can reuse it.
    """
    L = np.log(curve_matrix(market))
    Lc, _ = split_calm(L)
    mu, sd = Lc.mean(0), Lc.std(0)
    Z = (L - mu) / sd
    Zc, _ = split_calm(Z)
    _, _, Vt = np.linalg.svd(Zc.values, full_matrices=False)
    Vk = Vt.T[:, :k]
    resid = Z.values - Z.values @ (Vk @ Vk.T)
    return pd.Series(np.linalg.norm(resid, axis=1), index=Z.index)


def calm_zscore(series: pd.Series) -> pd.Series:
    """Standardize a score to z-units using calm-window mean/std (so a flag
    threshold like z>3 means '3 sigma versus the calm baseline')."""
    calm, _ = split_calm(series.to_frame("s"))
    mu, sd = calm["s"].mean(), calm["s"].std()
    return (series - mu) / sd


def robust_zscore(series: pd.Series) -> pd.Series:
    """Within-sample robust z-score using median and MAD (1.4826*MAD ~ sigma).

    Useful for non-stationary, heavy-tailed scores (like the PCA
    reconstruction-error) where calm-window sigma is too small and over-flags.
    """
    med = series.median()
    mad = 1.4826 * np.median(np.abs(series - med))
    return (series - med) / (mad if mad > 0 else 1.0)


# --------------------------------------------------------------------------- #
# Cyclical month encoding  (CitiBike trick, Bible p. 29)
# --------------------------------------------------------------------------- #

def cyclical_month(index: pd.DatetimeIndex) -> pd.DataFrame:
    """sin/cos encoding of calendar month: ``sin/cos(2*pi*month/12)``.

    Gas forward curves are strongly seasonal (winter premium); a naive 1..12
    integer breaks the December->January wrap.  The trig encoding keeps the
    cycle continuous (Bible CitiBike case, p. 29).
    """
    month = pd.DatetimeIndex(index).month.to_numpy()
    return pd.DataFrame(
        {
            "month_sin": np.sin(2 * np.pi * month / 12.0),
            "month_cos": np.cos(2 * np.pi * month / 12.0),
        },
        index=index,
    )


# --------------------------------------------------------------------------- #
# Baseline vs eval split
# --------------------------------------------------------------------------- #

def split_calm(df: pd.DataFrame):
    """Split a date-indexed frame into (calm baseline, evaluation) windows.

    Detectors are fit on the calm slice and scored on the rest -- never fit on
    the stress events you are trying to detect.
    """
    idx = pd.DatetimeIndex(df.index)
    calm_mask = (idx >= CALM_START) & (idx <= CALM_END)
    return df.loc[calm_mask], df.loc[~calm_mask]


def stress_spans():
    """Yield ``(label, start_ts, end_ts)`` for each named stress window, for
    overlaying shaded regions on time-series plots."""
    for label, (a, b) in STRESS_WINDOWS.items():
        yield label, pd.Timestamp(a), pd.Timestamp(b)


def shade_stress(ax, alpha: float = 0.12):
    """Overlay shaded stress windows on a matplotlib time-axis."""
    colors = ["tab:red", "tab:purple", "tab:orange", "tab:brown"]
    for (label, a, b), c in zip(stress_spans(), colors):
        ax.axvspan(a, b, color=c, alpha=alpha, label=label)


__all__ = [
    "MARKETS", "TENORS", "ALL_TENORS", "CALM_START", "CALM_END", "STRESS_WINDOWS",
    "load_wide", "load_long", "curve_matrix", "log_returns", "front_series",
    "aligned_front_returns", "cyclical_month", "split_calm", "stress_spans",
    "shade_stress", "pca_shape_score", "calm_zscore", "robust_zscore",
]
