"""Defense configurations, including targeted feature perturbation.

Perturbation acts on raw columns, before encoding, so a 'feature' is a clinical variable
(e.g. `num_medications`, `diag_1`), not a one-hot slot.

Strength convention (one knob `s` per perturbation, so families share an axis):
  noise mode (training data only; queries are untouched)
    numeric      x + N(0, (s * std)^2)
    categorical  randomized response: with prob s / (1 + s), replace with a draw from the marginal
  quant mode (deterministic; applied at training AND at inference, it is part of the model)
    numeric      quantile bins, count = max(2, round(8 / s)); value -> bin midpoint
    categorical  categories with share < 2% * s are merged into 'other'
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Perturbation:
    mode: str
    strength: float
    num_std: dict = field(default_factory=dict)
    cat_marg: dict = field(default_factory=dict)  # col -> (categories, probs)
    num_edges: dict = field(default_factory=dict)
    cat_keep: dict = field(default_factory=dict)

    @property
    def features(self):
        return list(self.num_std) + list(self.cat_marg)

    def train(self, X: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        if self.mode == "quant":
            return self.infer(X)
        X = X.copy()
        n, s = len(X), self.strength
        for c, sd in self.num_std.items():
            X[c] = X[c] + rng.normal(0.0, s * sd, n)  # NaN stays NaN
        p = s / (1.0 + s)
        for c, (cats, probs) in self.cat_marg.items():
            flip = rng.random(n) < p
            vals = X[c].to_numpy().copy()
            vals[flip] = rng.choice(cats, size=flip.sum(), p=probs)
            X[c] = vals
        return X

    def infer(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.mode != "quant":
            return X
        X = X.copy()
        for c, edges in self.num_edges.items():
            v = X[c].to_numpy()
            mids = (edges[:-1] + edges[1:]) / 2
            b = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(mids) - 1)
            X[c] = np.where(np.isnan(v), np.nan, mids[b])
        for c, keep in self.cat_keep.items():
            X[c] = X[c].where(X[c].isin(keep), "other")
        return X


def build_perturbation(X_ref: pd.DataFrame, features, num_cols, mode: str, strength: float) -> Perturbation:
    """Precomputes everything the perturbation needs from reference data (kept small so it
    can be shipped to worker processes)."""
    p = Perturbation(mode, strength)
    num_cols = set(num_cols)
    for c in features:
        col = X_ref[c]
        if c in num_cols:
            p.num_std[c] = float(col.std()) or 1.0
            nb = max(2, int(round(8 / strength)))
            p.num_edges[c] = np.unique(np.nanquantile(col.to_numpy(), np.linspace(0, 1, nb + 1)))
        else:
            vc = col.value_counts(normalize=True)
            p.cat_marg[c] = (vc.index.to_numpy(), vc.to_numpy())
            p.cat_keep[c] = set(vc[vc >= 0.02 * strength].index)
    if mode == "noise":
        p.num_edges, p.cat_keep = {}, {}
    return p


@dataclass
class Defense:
    name: str
    family: str  # none | l2 | fewer-epochs | dpsgd | perturb-<selector> | record-<selector>
    perturbation: Perturbation | None = None
    weight_decay: float = 0.0
    epsilon: float | None = None
    epochs: int | None = None
    params: dict = field(default_factory=dict)
    # record-targeted protection: flags over the evaluation pool, and how flagged records are protected
    flags: np.ndarray | None = None
    clip_norm: float | None = None
    smooth: float = 0.0
