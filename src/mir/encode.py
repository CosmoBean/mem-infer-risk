"""Turns a raw feature table into a numeric matrix for the MLP."""
from __future__ import annotations

import numpy as np
import pandas as pd


class Encoder:
    """Standardizes numeric columns (NaN -> 0 plus a missing indicator) and one-hot encodes
    categoricals. Categories seen fewer than `min_count` times share one 'other' slot."""

    def __init__(self, num_cols, cat_cols, min_count: int = 30):
        self.num_cols, self.cat_cols, self.min_count = list(num_cols), list(cat_cols), min_count

    def fit(self, X: pd.DataFrame) -> "Encoder":
        num = X[self.num_cols]
        self.mean = num.mean()
        self.std = num.std().fillna(1.0).replace(0, 1.0)
        self.nan_cols = [c for c in self.num_cols if num[c].isna().any()]
        self.levels = {}
        for c in self.cat_cols:
            vc = X[c].value_counts()
            self.levels[c] = pd.Index(sorted(vc[vc >= self.min_count].index))
        self.dim = len(self.num_cols) + len(self.nan_cols) + sum(len(v) + 1 for v in self.levels.values())
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        parts = [((X[self.num_cols] - self.mean) / self.std).fillna(0.0).to_numpy(np.float32),
                 X[self.nan_cols].isna().to_numpy(np.float32)]
        for c in self.cat_cols:
            lv = self.levels[c]
            idx = lv.get_indexer(X[c].to_numpy())
            idx[idx < 0] = len(lv)
            oh = np.zeros((n, len(lv) + 1), np.float32)
            oh[np.arange(n), idx] = 1.0
            parts.append(oh)
        return np.concatenate(parts, axis=1)
