"""Summaries and figures from one or more runs (seeds) of run_experiment.py.

  python scripts/analyze.py --out results/diabetes130_v3tuned results/diabetes130_v3tuned_s*
  python scripts/analyze.py results/wids2020_v2            # single run: --out defaults to the run

Each metric is averaged over seeds (sd across seeds shown as "mean ± sd").
Random-subset defenses are first averaged over their draws within a seed.
Writes summary.md, table.csv and pareto_k<k>_<mode>.png into --out.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Reference categorical palette in fixed order; gray for context series.
C1, C2, C3, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
ATTACK = "tpr@0.01"
KEYS = ["name", "family", "curve", "mode", "strength", "k"]


def load_run(run: Path) -> pd.DataFrame:
    d = pd.read_csv(run / "metrics.csv")
    for c in ["mode", "k", "strength"]:
        if c not in d:
            d[c] = np.nan
    d["mode"] = d["mode"].fillna("")
    pert = d.family.str.startswith("perturb")
    rec = d.family.str.startswith("record")
    d.loc[rec, "k"] = -1
    d["curve"] = d.family
    d.loc[pert, "curve"] = d.loc[pert].apply(
        lambda r: f"{r.family}-{r['mode']}" + ("" if r.family == "perturb-all" else f"-k{int(r.k)}"), axis=1)
    d.loc[rec, "curve"] = d.loc[rec].apply(lambda r: f"{r.family}-{r['mode']}", axis=1)
    num = [c for c in d.select_dtypes("number").columns if c not in ("strength", "k")]
    for fam, fmt_name in [("perturb-random", lambda r: f"random(mean)_k{int(r.k)}_{r['mode']}{r.strength:g}"),
                          ("record-random", lambda r: f"rec-random(mean)_{r['mode']}"
                                            f"{(1 / r.strength if r['mode'] == 'clip' else r.strength):g}")]:
        rnd = d[d.family == fam]  # random draws -> one row per (k, mode, strength)
        if not rnd.empty:
            agg = rnd.groupby(["curve", "family", "mode", "strength", "k"], as_index=False)[num].mean()
            agg["name"] = agg.apply(fmt_name, axis=1)
            d = pd.concat([d[d.family != fam], agg], ignore_index=True)
    return d


def combine(runs: list[Path]) -> pd.DataFrame:
    d = pd.concat([load_run(r).assign(seed=i) for i, r in enumerate(runs)], ignore_index=True)
    d["k"] = d["k"].fillna(-1)
    d["strength"] = d["strength"].fillna(-1)
    num = [c for c in d.select_dtypes("number").columns if c not in ("strength", "k", "seed")]
    g = d.groupby(KEYS, as_index=False, dropna=False)
    mean = g[num].mean()
    sd = g[num].std()
    sd = sd[num].rename(columns={c: f"{c}__sd" for c in num})
    out = pd.concat([mean.reset_index(drop=True), sd.reset_index(drop=True)], axis=1)
    out["n_seeds"] = g.size()["size"].to_numpy()
    return out


# ---------------------------------------------------------------------------------------
def base_rows(d):
    return d[d.name == "none"]


BASE = {"epochs": 40, "wd": 0.0}  # set from the run's args in report()


def curve_rows(d, curve):
    """Every defense curve passes through the base model, except DP-SGD. The base row gets
    the strength it has on that curve (its epoch count, its weight decay, or 0 noise)."""
    c = d[d.curve == curve]
    if curve == "dpsgd":
        return c
    b = base_rows(d).copy()
    b["family"] = c.family.iloc[0] if len(c) else b.family
    b["strength"] = {"fewer-epochs": BASE["epochs"], "l2": BASE["wd"]}.get(curve, 0.0)
    return pd.concat([b, c])


def best_at_least(curve: pd.DataFrame, util: float, col=ATTACK, tol=0.002):
    """Lowest attack success any setting on this curve reaches while keeping task AUROC
    within `tol` of `util` or above. Curves are not monotone (e.g. weak L2 can hurt both),
    so this frontier is the fair 'matched utility' comparison rather than interpolation."""
    ok = curve[curve.util_auc >= util - tol]
    return float(ok[col].min()) if len(ok) else np.nan


def matched(d: pd.DataFrame, ref: str, others: list[str]) -> pd.DataFrame:
    rows = []
    for _, r in d[d.curve == ref].sort_values("strength").iterrows():
        row = {"defense": r["name"], "util_auc": r.util_auc, ref: r[ATTACK]}
        for o in others:
            row[o] = best_at_least(curve_rows(d, o), r.util_auc)
        rows.append(row)
    return pd.DataFrame(rows)


def pm(d, col, digits=3):
    v = d[col].round(digits).astype(str)
    sdc = f"{col}__sd"
    if sdc not in d or d[sdc].isna().all():
        return v
    return v + " ± " + d[sdc].fillna(0).round(digits).astype(str)


def fmt(df):
    return df.to_markdown(index=False, floatfmt=".3f")


# ---------------------------------------------------------------------------------------
def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_xlabel("Task AUROC on held-out patients (higher is better)", color=INK2, fontsize=9)
    ax.set_ylabel("Attack TPR at 1% FPR (lower is better)", color=INK2, fontsize=9)


def by_strength(c: pd.DataFrame) -> pd.DataFrame:
    """Order a curve from the base model to the strongest setting. Fewer epochs and smaller
    DP epsilon mean a stronger defense."""
    flip = c.family.isin(["fewer-epochs", "dpsgd"])
    key = np.where(flip, -c.strength, c.strength)
    return c.iloc[np.argsort(key, kind="stable")]


def draw(ax, c, color, label, marker="o", dy=0, direct=True):
    c = by_strength(c)
    if c.empty:
        return
    xe = c["util_auc__sd"] if "util_auc__sd" in c else None
    ye = c[f"{ATTACK}__sd"] if f"{ATTACK}__sd" in c else None
    ax.errorbar(c.util_auc, c[ATTACK], xerr=xe, yerr=ye, color=color, lw=2, marker=marker, ms=7,
                markeredgecolor="white", markeredgewidth=1.2, elinewidth=1, capsize=0, label=label)
    if direct:
        ax.annotate(label, (c.util_auc.iloc[-1], c[ATTACK].iloc[-1]), xytext=(6, dy), textcoords="offset points",
                    fontsize=8, color=INK2, va="center")


def pareto(d: pd.DataFrame, title: str, path: Path, k: int, mode="noise"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    none = base_rows(d).iloc[0]
    a, b = axes
    style(a, f"Which {k} features to perturb ({mode})")
    # these curves end close together, so the left panel relies on its legend
    draw(a, curve_rows(d, f"perturb-shap-{mode}-k{k}"), C1, "SHAP top-k", direct=False)
    draw(a, curve_rows(d, f"perturb-random-{mode}-k{k}"), C2, "random k", direct=False)
    draw(a, curve_rows(d, f"perturb-rarity-{mode}-k{k}"), C3, "rarity top-k", direct=False)
    draw(a, curve_rows(d, f"perturb-all-{mode}"), GRAY, "all features", marker="s", direct=False)
    style(b, "Targeted perturbation vs standard defenses")
    draw(b, curve_rows(d, f"perturb-shap-{mode}-k{k}"), C1, "SHAP top-k")
    draw(b, curve_rows(d, "l2"), C2, "L2 weight decay")
    draw(b, curve_rows(d, "fewer-epochs"), C3, "training epochs", dy=11)
    draw(b, curve_rows(d, "dpsgd"), GRAY, "DP-SGD", marker="s")
    for ax in axes:
        ax.scatter([none.util_auc], [none[ATTACK]], color=INK, s=55, zorder=5)
        ax.annotate("base model", (none.util_auc, none[ATTACK]), xytext=(6, 6), textcoords="offset points",
                    fontsize=8, color=INK)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def pareto_records(d: pd.DataFrame, title: str, path: Path, mode: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    none = base_rows(d).iloc[0]
    a, b = axes
    style(a, f"Which records to protect ({mode})")
    draw(a, curve_rows(d, f"record-model-{mode}"), C1, "predicted-vulnerable", direct=False)
    draw(a, curve_rows(d, f"record-random-{mode}"), C2, "random (same share)", direct=False)
    draw(a, curve_rows(d, f"record-pos-{mode}"), C3, "all positives", direct=False)
    draw(a, curve_rows(d, f"record-all-{mode}"), GRAY, "all records", marker="s", direct=False)
    style(b, "Record-targeted protection vs standard defenses")
    draw(b, curve_rows(d, f"record-model-{mode}"), C1, "predicted-vulnerable")
    draw(b, curve_rows(d, "l2"), C2, "L2 weight decay")
    draw(b, curve_rows(d, "fewer-epochs"), C3, "training epochs", dy=11)
    draw(b, curve_rows(d, "dpsgd"), GRAY, "DP-SGD", marker="s")
    for ax in axes:
        ax.scatter([none.util_auc], [none[ATTACK]], color=INK, s=55, zorder=5)
        ax.annotate("base model", (none.util_auc, none[ATTACK]), xytext=(6, 6), textcoords="offset points",
                    fontsize=8, color=INK)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def cost_to_reach(d: pd.DataFrame, curves: list[str], target: float, groups: list[str]) -> pd.DataFrame:
    """For each defense curve, the most accurate setting whose attack TPR@1% is at or below
    `target`, and its task AUROC change vs the base model, overall and per group."""
    none = base_rows(d).iloc[0]
    rows = []
    for c in curves:
        cr = curve_rows(d, c)
        ok = cr[cr[ATTACK] <= target]
        r = {"defense": c}
        if ok.empty:
            r["setting"] = "not reached"
        else:
            best = ok.loc[ok.util_auc.idxmax()]
            r["setting"] = best["name"]
            r["attack TPR@1%"] = round(best[ATTACK], 3)
            r["ΔAUROC overall"] = round(best.util_auc - none.util_auc, 3)
            for g in groups:
                col = f"util_auc[{g}]"
                if col in best:
                    r[f"Δ {g}"] = round(best[col] - none[col], 3)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------
def group_values(d, attr):
    return sorted({c.split("=", 1)[1][:-1] for c in d.columns
                   if c.startswith(f"vuln_mean[{attr}=") and not c.endswith("__sd")})


def report(runs: list[Path], out: Path):
    out.mkdir(parents=True, exist_ok=True)
    d = combine(runs)
    d.to_csv(out / "table.csv", index=False)
    rks = [json.load(open(r / "rankings.json")) for r in runs]
    args = json.load(open(runs[0] / "args.json"))
    BASE["epochs"], BASE["wd"] = args.get("base_epochs", 40), args.get("base_wd", 0.0)
    title = out.name
    L = [f"# {title}", "",
         f"Runs: {', '.join(r.name for r in runs)}. With several runs, values are mean ± sd across seeds.", "",
         f"Base model: {args.get('base_epochs', 40)} epochs, weight decay {args.get('base_wd', 0.0)}. "
         f"{args['models']} models per defense, pools of {args['pool']} patients, {args['n_test']} test patients.", ""]
    r2 = [rk["r2"] for rk in rks]
    r2f = [rk.get("r2_features_only", np.nan) for rk in rks]
    L += [f"Vulnerability regressor R²: {np.mean(r2):.3f} with the label as input; "
          f"{np.nanmean(r2f):.3f} from features alone.", ""]
    for i, rk in enumerate(rks):
        L += [f"- run {i} top-5: " + "; ".join(f"**{k}** {', '.join(list(v)[:5])}" for k, v in rk.items()
                                               if not k.startswith("r2"))]
    L += [""]

    cols = ["util_auc", "auc", ATTACK, "tpr@0.001", "emp_eps"]

    def table(rows):
        t = pd.DataFrame({"defense": rows["name"].to_numpy()})
        for c in cols:
            t[c] = pm(rows, c).to_numpy()
        return t

    std = d[d.family.isin(["none", "l2", "fewer-epochs", "dpsgd"])].sort_values(["family", "strength"])
    L += ["## Standard defenses", "", fmt(table(std)), ""]
    modes = sorted(m for m in d["mode"].unique() if m)
    for mode in modes:
        p = d[d.family.str.startswith("perturb") & (d["mode"] == mode)].sort_values(["curve", "strength"])
        t = table(p)
        t["vuln rank corr vs base"] = p["vuln_spearman_vs_none"].round(3).to_numpy()
        t["top-1% overlap vs base"] = p["top1pct_overlap_vs_none"].round(3).to_numpy()
        L += [f"## Feature perturbation ({mode})", "", fmt(t), ""]
        ks = sorted({int(c.rsplit("-k", 1)[1]) for c in d.curve.unique() if c.startswith(f"perturb-shap-{mode}-k")})
        for k in ks:
            ref = f"perturb-shap-{mode}-k{k}"
            others = [f"perturb-random-{mode}-k{k}", f"perturb-rarity-{mode}-k{k}", f"perturb-perm-{mode}-k{k}",
                      f"perturb-all-{mode}", "l2", "fewer-epochs", "dpsgd"]
            L += [f"### Attack TPR@1%FPR at the same task AUROC as each SHAP top-{k} point",
                  "Each other column: the lowest attack TPR that defense reaches at any setting whose task "
                  "AUROC is no more than 0.002 below this SHAP point (the base model counts as a setting of "
                  "every curve except DP-SGD). NaN means no setting is that accurate.", "",
                  fmt(matched(d, ref, others)), ""]
            pareto(d, f"{title}: privacy vs utility", out / f"pareto_k{k}_{mode}.png", k, mode)

    rmodes = sorted(m for m in d.loc[d.family.str.startswith("record"), "mode"].unique() if m)
    rec_curves = []
    for mode in rmodes:
        p = d[d.family.str.startswith("record") & (d["mode"] == mode)].sort_values(["curve", "strength"])
        t = table(p)
        t["flagged share"] = p["share"].round(3).to_numpy() if "share" in p else np.nan
        t["vuln rank corr vs base"] = p["vuln_spearman_vs_none"].round(3).to_numpy()
        L += [f"## Record-targeted protection ({mode})", "",
              "Selectors: `model` = top records by predicted vulnerability g(x, y); `pos` = all positive-label "
              "records; `posminor` = positives in a minority group (race not White, or age < 50); `random` = random "
              "records at the same share as `model` (mean of draws); `all` = every record.", "", fmt(t), ""]
        ref = f"record-model-{mode}"
        others = [f"record-random-{mode}", f"record-pos-{mode}", f"record-posminor-{mode}", f"record-all-{mode}",
                  "l2", "fewer-epochs", "dpsgd"]
        L += [f"### Attack TPR@1%FPR at the same task AUROC as each predicted-vulnerable ({mode}) point",
              "Same construction as the feature tables: lowest attack TPR each defense reaches without losing "
              "more than 0.002 AUROC relative to this point.", "", fmt(matched(d, ref, others)), ""]
        pareto_records(d, f"{title}: record-targeted protection", out / f"pareto_records_{mode}.png", mode)
        rec_curves += [f"record-{s}-{mode}" for s in ["model", "pos", "posminor", "random", "all"]]
    gcols = [c.split("[", 1)[1][:-1] for c in d.columns
             if c.startswith("util_auc[") and not c.endswith("__sd") and (c.startswith("util_auc[race") or c.startswith("util_auc[age"))]
    curves = ["l2", "fewer-epochs", "dpsgd"] + [c for c in rec_curves if c in set(d.curve)]
    feat = sorted(c for c in d.curve.unique() if c.startswith("perturb-shap") or c.startswith("perturb-all"))
    curves += feat
    for target in [0.015, 0.012]:
        L += [f"## Who pays: AUROC change to bring attack TPR@1% to ≤ {target} (chance = 0.010)", "",
              "For each defense, its most accurate setting that reaches the target; Δ is task AUROC minus the base "
              "model's, overall and per group (negative = worse).", "",
              fmt(cost_to_reach(d, curves, target, gcols)), ""]

    focus = d[d.family.isin(["none", "l2", "fewer-epochs", "dpsgd"])
              | d.name.str.match(r"rec-(model|pos|all)_(clip0\.3|smooth0\.3)$")
              | d.name.str.match(r"(shap|rarity)_k\d+_noise[12]$") | d.name.str.match(r"all_k\d+_noise1$")]
    for attr in ["race", "sex", "age"]:
        gs = group_values(d, attr)
        if not gs:
            continue
        nn = {g: int(np.nan_to_num(base_rows(d)[f"n_neg_pooled[{attr}={g}]"].iloc[0])) for g in gs}
        L += [f"## Groups by {attr}", "",
              "One attacker threshold for everyone (set at 1% FPR over all records). "
              "Pooled non-member counts per run: " + ", ".join(f"{g} {v}" for g, v in nn.items()) + ".", ""]
        for metric, lab in [("util_auc", "Task AUROC"), ("tpr@0.01", "Attack TPR at the global 1%-FPR threshold"),
                            ("fpr@0.01", "Attack FPR (non-members wrongly flagged) at that threshold"),
                            ("vuln_mean", "Mean per-record vulnerability")]:
            t = pd.DataFrame({"defense": focus["name"].to_numpy()})
            for g in gs:
                col = f"{metric}[{attr}={g}]"
                if col in focus:
                    t[g] = pm(focus, col).to_numpy()
            L += [f"**{lab}**", "", fmt(t), ""]
    (out / "summary.md").write_text("\n".join(L))
    print(f"wrote {out}/summary.md, table.csv, pareto plots")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    report(a.runs, a.out or a.runs[0])
