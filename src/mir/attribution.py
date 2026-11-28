"""Ranking raw features by how much they drive per-record membership vulnerability.

A membership attacker sees model outputs, not features, so SHAP cannot be run on it
directly. Instead we fit g(x) ~ v(x), where v is the per-record LiRA vulnerability, and
explain g. Comparison rankers: permutation importance on g, a data-only rarity
heuristic, and random order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


def _ordinal(X: pd.DataFrame, cat_cols) -> pd.DataFrame:
    X = X.copy()
    for c in cat_cols:
        X[c] = X[c].astype("category").cat.codes.astype(float)
    return X.astype(float)


LABEL = "__label__"


def model_based_rankings(X: pd.DataFrame, v: np.ndarray, cat_cols, seed: int = 0, y: np.ndarray | None = None):
    """The label is given to g as an input (vulnerability depends strongly on which class a
    record is in) but is never ranked: only features can be perturbed."""
    import shap
    from xgboost import XGBRegressor

    ok = np.isfinite(v)
    Xo = _ordinal(X, cat_cols)
    if y is not None:
        Xo[LABEL] = y.astype(float)
    Xo, v = Xo[ok], v[ok]
    Xtr, Xte, vtr, vte = train_test_split(Xo, v, test_size=0.25, random_state=seed)
    g = XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.8,
                     colsample_bytree=0.8, min_child_weight=5, random_state=seed, n_jobs=4)
    g.fit(Xtr, vtr)
    r2 = float(r2_score(vte, g.predict(Xte)))
    sv = shap.TreeExplainer(g).shap_values(Xte)
    shap_imp = pd.Series(np.abs(sv).mean(0), index=Xo.columns).drop(LABEL, errors="ignore")
    perm = permutation_importance(g, Xte, vte, n_repeats=5, random_state=seed, n_jobs=4)
    perm_imp = pd.Series(perm.importances_mean, index=Xo.columns).drop(LABEL, errors="ignore")
    return {
        "shap": shap_imp.sort_values(ascending=False),
        "perm": perm_imp.sort_values(ascending=False),
        "r2": r2,
    }


def rarity_ranking(X: pd.DataFrame, num_cols) -> pd.Series:
    """Mean surprisal -log p(value) of each column (numeric columns in 10 quantile bins,
    missing as its own value). Columns where records tend to take rare values rank first."""
    out = {}
    for c in X.columns:
        col = X[c]
        if c in set(num_cols):
            col = pd.qcut(col, 10, duplicates="drop").astype(str)
        p = col.map(col.value_counts(normalize=True)).to_numpy(float)
        out[c] = float(-np.log(p).mean())
    return pd.Series(out).sort_values(ascending=False)


def random_ranking(cols, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    order = rng.permutation(list(cols))
    return pd.Series(np.arange(len(order), 0, -1, dtype=float), index=order)


class VulnerabilityModel:
    """g(x, y) ~ per-record vulnerability, used to flag records for record-targeted protection.

    Fit on the attribution pool and applied to other pools, so categorical codes come from
    the fitting data (unseen categories map to -1)."""

    def __init__(self, cat_cols, seed: int = 0):
        self.cat_cols, self.seed = list(cat_cols), seed

    def _frame(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        X = X.copy()
        for c in self.cat_cols:
            X[c] = pd.Categorical(X[c].astype(str), categories=self.cats[c]).codes.astype(float)
        X = X.astype(float)
        X[LABEL] = y.astype(float)
        return X

    def fit(self, X: pd.DataFrame, v: np.ndarray, y: np.ndarray):
        from xgboost import XGBRegressor
        self.cats = {c: sorted(X[c].astype(str).unique()) for c in self.cat_cols}
        ok = np.isfinite(v)
        self.g = XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.03, subsample=0.8,
                              colsample_bytree=0.8, min_child_weight=5, random_state=self.seed, n_jobs=4)
        self.g.fit(self._frame(X, y)[ok], v[ok])
        return self

    def predict(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        return self.g.predict(self._frame(X, y))
