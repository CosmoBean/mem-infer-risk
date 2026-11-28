"""Per-record vulnerability of the base model, broken down by outcome label and group.

  python scripts/vuln_breakdown.py results/diabetes130_v3tuned_s0 results/diabetes130_v3tuned_s1 ...

Rebuilds each run's eval-pool indices from its seed (same permutation as run_experiment.py),
pools records across the runs given, and reports mean vulnerability with 95% bootstrap CIs.
Writes nothing; prints markdown tables.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mir.data import UNKNOWN, load  # noqa: E402


def ci(x, rng, B=2000):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan, np.nan, np.nan, len(x)
    bs = rng.choice(x, (B, len(x))).mean(1)
    return x.mean(), *np.percentile(bs, [2.5, 97.5]), len(x)


def cell(t):
    m, lo, hi, n = t
    return "n/a" if np.isnan(m) else f"{m:.2f} [{lo:.2f}, {hi:.2f}] (n={n})"


def main(runs):
    rng = np.random.default_rng(0)
    frames, cache = [], {}
    for run in runs:
        a = json.load(open(run / "args.json"))
        ds = cache.setdefault(a["dataset"], load(a["dataset"]))
        perm = np.random.default_rng(a["seed"]).permutation(len(ds.y))
        ev = perm[a["n_test"] + a["pool"]:a["n_test"] + 2 * a["pool"]]
        df = pd.DataFrame({"vuln": np.load(run / "vulnerability.npz")["none"], "label": ds.y[ev]})
        for c in ds.groups.columns:
            df[c] = ds.groups[c].to_numpy()[ev]
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    print(f"### Base-model vulnerability, {len(runs)} run(s) pooled ({len(df)} record-runs)\n")
    top = df.vuln >= df.vuln.quantile(0.99)
    print(f"Positive-label share: all records {df.label.mean():.3f}; top-1% most vulnerable {df.label[top].mean():.3f}\n")
    print("| outcome | mean vulnerability [95% CI] |\n|---|---|")
    for lab in [0, 1]:
        print(f"| label={lab} | {cell(ci(df.vuln[df.label == lab], rng))} |")
    print()
    for c in [c for c in df.columns if c not in ("vuln", "label")]:
        print(f"| {c} | label=0 | label=1 |\n|---|---|---|")
        for g in sorted(v for v in df[c].unique() if v != UNKNOWN):
            m = df[c] == g
            print(f"| {g} | {cell(ci(df.vuln[m & (df.label == 0)], rng))} | {cell(ci(df.vuln[m & (df.label == 1)], rng))} |")
        print()


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
