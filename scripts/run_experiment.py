"""End-to-end experiment: attribution phase, then evaluation of every defense.

  python scripts/run_experiment.py --dataset diabetes130
  python scripts/run_experiment.py --dataset wids2020 --quick

Data split (by patient; each row is one patient):
  test   held-out records for task utility (AUROC), never trained on
  attr   attribution pool: LiRA with undefended models -> per-record vulnerability ->
         feature rankings (SHAP / permutation / rarity / random)
  eval   evaluation pool: for every defense, M models each trained on a random half;
         LiRA with each model as the target and the rest as the attacker's shadows.
         The shadows use the same defense (the attacker knows the defense).
Rankings come from `attr` only, so the defense is never tuned on the data it is scored on.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mir import attribution, lira  # noqa: E402
from mir.data import UNKNOWN, load  # noqa: E402
from mir.defenses import Defense, build_perturbation  # noqa: E402
from mir.encode import Encoder  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _fit_predict(Xpool, ypool, train_idx, Xtest, enc, defense, seed):
    import torch

    from mir.train import logits, train_mlp
    torch.set_num_threads(1)
    pert = defense.perturbation
    Xtr = Xpool.iloc[train_idx]
    if pert is not None:
        Xtr = pert.train(Xtr, np.random.default_rng(100_003 * (seed + 1)))
    flags = defense.flags[train_idx] if defense.flags is not None else None
    model = train_mlp(enc.transform(Xtr), ypool[train_idx], seed, epochs=defense.epochs,
                      weight_decay=defense.weight_decay, epsilon=defense.epsilon,
                      flags=flags, clip_norm=defense.clip_norm, smooth=defense.smooth)
    Xq, Xt = (pert.infer(Xpool), pert.infer(Xtest)) if pert is not None else (Xpool, Xtest)
    return logits(model, enc.transform(Xq)), logits(model, enc.transform(Xt))


def train_population(Xpool, ypool, member, Xtest, enc, defense, jobs):
    res = Parallel(n_jobs=jobs)(
        delayed(_fit_predict)(Xpool, ypool, np.flatnonzero(member[m]), Xtest, enc, defense, m)
        for m in range(len(member)))
    z_pool = np.stack([r[0] for r in res])
    z_test = np.stack([r[1] for r in res])
    return lira.phi_from_logits(z_pool, ypool[None, :]), z_test


def half_masks(M, N, rng):
    return np.stack([rng.permutation(N) < N // 2 for _ in range(M)])


def group_masks(groups: pd.DataFrame):
    out = {}
    for col in groups.columns:
        for val in sorted(v for v in groups[col].unique() if v != UNKNOWN):
            out[f"{col}={val}"] = (groups[col] == val).to_numpy()
    return out


def utility(z_test, y_test, gmasks):
    out = {"all": np.mean([roc_auc_score(y_test, z) for z in z_test])}
    for g, m in gmasks.items():
        if 0 < y_test[m].sum() < m.sum():
            out[g] = np.mean([roc_auc_score(y_test[m], z[m]) for z in z_test])
    return out


def record_flags(args, vmodel, X_ev, y_ev, groups_ev, seed):
    """Which evaluation-pool records get record-targeted protection. Each selector except
    `posminor` and `all` flags the same share of records: the outcome prevalence. Every
    selector is a fixed function of (features, label, group), so it is applied identically
    when the attacker trains shadow models."""
    n = len(y_ev)
    q = int(round(y_ev.mean() * n))
    out = {}
    score = vmodel.predict(X_ev, y_ev)
    out["model"] = np.zeros(n, bool)
    out["model"][np.argsort(-score)[:q]] = True
    out["pos"] = y_ev == 1
    race, age = groups_ev["race"].to_numpy(), groups_ev["age"].to_numpy()
    minority = ((race != "White") & (race != UNKNOWN)) | (age == "<50")
    out["posminor"] = (y_ev == 1) & minority
    for r in range(args.random_draws):
        f = np.zeros(n, bool)
        f[np.random.default_rng(5000 + 17 * seed + r).permutation(n)[:q]] = True
        out[f"random{r}"] = f
    out["all"] = np.ones(n, bool)
    return out


def build_record_defenses(args, flags):
    base = dict(weight_decay=args.base_wd, epochs=args.base_epochs)
    defs = []
    for sel, f in flags.items():
        fam = "record-random" if sel.startswith("random") else f"record-{sel}"
        share = float(f.mean())
        for c in args.clip:
            defs.append(Defense(f"rec-{sel}_clip{c:g}", fam, **base, flags=f, clip_norm=c,
                                params={"selector": sel, "mode": "clip", "strength": 1 / c, "share": share}))
        for a in args.smooth:
            defs.append(Defense(f"rec-{sel}_smooth{a:g}", fam, **base, flags=f, smooth=a,
                                params={"selector": sel, "mode": "smooth", "strength": a, "share": share}))
    return defs


def select_epochs(args, X, y, enc, candidates, jobs):
    """Choose the base model's epoch count on a validation split of the attribution pool:
    half trains, half validates, 3 seeds per candidate."""
    import torch  # noqa: F401
    rng = np.random.default_rng(args.seed + 99)
    idx = rng.permutation(len(y))
    tr, va = idx[: len(y) // 2], idx[len(y) // 2:]

    def score(e, s):
        import torch as T

        from mir.train import logits, train_mlp
        T.set_num_threads(1)
        m = train_mlp(enc.transform(X.iloc[tr]), y[tr], s, epochs=e, weight_decay=args.base_wd)
        return e, roc_auc_score(y[va], logits(m, enc.transform(X.iloc[va])))

    res = Parallel(n_jobs=jobs)(delayed(score)(e, s) for e in candidates for s in range(3))
    by = {e: float(np.mean([a for e2, a in res if e2 == e])) for e in candidates}
    return max(by, key=by.get), by


def build_defenses(args, X_ref, num_cols, rankings):
    """Every defense except DP-SGD starts from the base training recipe (--base-wd,
    --base-epochs) and changes one thing: weight decay, epoch count, or feature perturbation."""
    base = dict(weight_decay=args.base_wd, epochs=args.base_epochs)
    defs = [Defense("none", "none", **base)]
    # L2 is weight decay on top of the base epoch budget; the epochs sweep keeps the base weight decay.
    defs += [Defense(f"l2_wd{w:g}", "l2", weight_decay=w, epochs=args.base_epochs, params={"strength": w})
             for w in args.l2]
    defs += [Defense(f"epochs_e{e}", "fewer-epochs", epochs=e, weight_decay=args.base_wd, params={"strength": e})
             for e in args.epochs]
    defs += [Defense(f"dpsgd_eps{e:g}", "dpsgd", epsilon=e, params={"strength": e}) for e in args.dp_eps]
    cols = list(X_ref.columns)
    selectors = {}
    for k in args.k:
        for name, r in rankings.items():
            selectors[(name, k)] = list(r.index[:k])
        for r in range(args.random_draws):  # several random subsets, so one lucky draw can't decide it
            selectors[(f"random{r}", k)] = list(np.random.default_rng(1000 + 37 * k + r).permutation(cols)[:k])
    selectors[("all", len(cols))] = cols
    for mode in ([] if args.no_features else args.modes):
        for (sel, _), feats in selectors.items():
            for s in args.strengths:
                k = len(feats)
                fam = "random" if sel.startswith("random") else sel
                defs.append(Defense(
                    f"{sel}_k{k}_{mode}{s:g}", f"perturb-{fam}", **base,
                    perturbation=build_perturbation(X_ref, feats, num_cols, mode, s),
                    params={"selector": sel, "k": k, "mode": mode, "strength": s, "features": feats}))
    return defs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["diabetes130", "wids2020"])
    ap.add_argument("--pool", type=int, default=10_000, help="size of each of the attr and eval pools")
    ap.add_argument("--n-test", type=int, default=10_000)
    ap.add_argument("--models", type=int, default=16, help="models per defense (LiRA population)")
    ap.add_argument("--attr-models", type=int, default=32, help="models in the attribution phase")
    ap.add_argument("--k", type=lambda s: [int(x) for x in s.split(",")], default=[5])
    ap.add_argument("--strengths", type=lambda s: [float(x) for x in s.split(",")], default=[0.5, 1.0, 2.0])
    ap.add_argument("--modes", type=lambda s: s.split(","), default=["noise"])
    ap.add_argument("--l2", type=lambda s: [float(x) for x in s.split(",") if x], default=[1e-3, 1e-2])
    ap.add_argument("--epochs", type=lambda s: [int(x) for x in s.split(",") if x], default=[20, 10, 5])
    ap.add_argument("--dp-eps", type=lambda s: [float(x) for x in s.split(",") if x], default=[8.0, 2.0, 0.5])
    ap.add_argument("--random-draws", type=int, default=5)
    ap.add_argument("--base-wd", type=float, default=0.0, help="weight decay for `none` and perturbation defenses")
    ap.add_argument("--base-epochs", type=int, default=40, help="epochs for `none` and perturbation defenses")
    ap.add_argument("--select-epochs", type=lambda s: [int(x) for x in s.split(",") if x], default=[],
                    help="if given, choose --base-epochs from these on a validation split of the attr pool")
    ap.add_argument("--clip", type=lambda s: [float(x) for x in s.split(",") if x], default=[],
                    help="per-record gradient-norm caps for record-targeted clipping (empty: skip)")
    ap.add_argument("--smooth", type=lambda s: [float(x) for x in s.split(",") if x], default=[],
                    help="label-smoothing amounts for record-targeted smoothing (empty: skip)")
    ap.add_argument("--no-features", action="store_true", help="skip feature-perturbation defenses")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--quick", action="store_true", help="tiny run to check the pipeline end to end")
    args = ap.parse_args()
    if args.quick:
        args.pool, args.n_test, args.models, args.attr_models = 2000, 2000, 6, 6
        args.strengths, args.l2, args.epochs, args.dp_eps, args.random_draws = [1.0], [1e-2], [5], [4.0], 2

    out = Path(args.out) / (args.dataset + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(args), open(out / "args.json", "w"), indent=2)

    ds = load(args.dataset)
    log(f"{ds.name}: {len(ds.y)} patients, {ds.X.shape[1]} raw features, prevalence {ds.y.mean():.3f}")
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(ds.y))
    need = args.n_test + 2 * args.pool
    assert need <= len(perm), f"need {need} records, have {len(perm)}"
    test, attr, ev = perm[:args.n_test], perm[args.n_test:args.n_test + args.pool], perm[args.n_test + args.pool:need]

    # Everything the defender fits (encoder, perturbation statistics) uses the attr pool only.
    enc = Encoder(ds.num_cols, ds.cat_cols).fit(ds.X.iloc[attr])
    log(f"encoded dimension {enc.dim}")
    X_test, y_test = ds.X.iloc[test].reset_index(drop=True), ds.y[test]
    g_test = group_masks(ds.groups.iloc[test].reset_index(drop=True))

    # ---- attribution phase -------------------------------------------------------------
    X_attr, y_attr = ds.X.iloc[attr].reset_index(drop=True), ds.y[attr]
    if args.select_epochs:
        args.base_epochs, by = select_epochs(args, X_attr, y_attr, enc, args.select_epochs, args.jobs)
        log("validation AUROC by epochs: " + ", ".join(f"{e}: {a:.3f}" for e, a in by.items())
            + f" -> base epochs {args.base_epochs}")
        args.epoch_selection = by
        # the fewer-epochs sweep should not duplicate the base model
        args.epochs = [e for e in args.epochs if e != args.base_epochs]
        json.dump(vars(args), open(out / "args.json", "w"), indent=2, default=str)
    mem_attr = half_masks(args.attr_models, args.pool, rng)
    log("attribution phase: training undefended population on attr pool")
    base_def = Defense("none", "none", weight_decay=args.base_wd, epochs=args.base_epochs)
    phi_attr, _ = train_population(X_attr, y_attr, mem_attr, X_test, enc, base_def, args.jobs)
    v_attr = lira.vulnerability(phi_attr, mem_attr)
    mb = attribution.model_based_rankings(X_attr, v_attr, ds.cat_cols, seed=args.seed, y=y_attr)
    rankings = {"shap": mb["shap"], "perm": mb["perm"],
                "rarity": attribution.rarity_ranking(X_attr, ds.num_cols),
                }
    r2_nolabel = attribution.model_based_rankings(X_attr, v_attr, ds.cat_cols, seed=args.seed)["r2"]
    log(f"vulnerability regressor R^2 on held-out attr records: {mb['r2']:.3f} with label, {r2_nolabel:.3f} features only")
    for name, r in rankings.items():
        log(f"  top-10 {name}: {list(r.index[:10])}")
    json.dump({"r2": mb["r2"], "r2_features_only": r2_nolabel, **{n: {k: float(v) for k, v in r.head(25).items()} for n, r in rankings.items()}},
              open(out / "rankings.json", "w"), indent=2)

    # ---- evaluation phase --------------------------------------------------------------
    X_ev, y_ev = ds.X.iloc[ev].reset_index(drop=True), ds.y[ev]
    g_ev = group_masks(ds.groups.iloc[ev].reset_index(drop=True))
    mem_ev = half_masks(args.models, args.pool, rng)
    defenses = build_defenses(args, X_attr, ds.num_cols, rankings)
    if args.clip or args.smooth:
        vmodel = attribution.VulnerabilityModel(ds.cat_cols, seed=args.seed).fit(X_attr, v_attr, y_attr)
        flags = record_flags(args, vmodel, X_ev, y_ev, ds.groups.iloc[ev].reset_index(drop=True), args.seed)
        for sel, f in flags.items():
            log(f"  record selector {sel}: {f.mean():.3f} of eval pool flagged, "
                f"{(f & (y_ev == 1)).sum() / max(1, f.sum()):.2f} positive")
        defenses += build_record_defenses(args, flags)
    log(f"evaluation phase: {len(defenses)} defenses x {args.models} models")

    rows, vulns = [], {}
    for i, d in enumerate(defenses):
        t0 = time.time()
        phi, z_test = train_population(X_ev, y_ev, mem_ev, X_test, enc, d, args.jobs)
        rep, s_pool, l_pool = lira.attack_report(phi, mem_ev, g_ev)
        util = utility(z_test, y_test, g_test)
        v = lira.vulnerability(phi, mem_ev)
        vulns[d.name] = v
        row = {"name": d.name, "family": d.family, **{k: v_ for k, v_ in d.params.items() if k != "features"},
               "features": ",".join(d.params.get("features", [])) if d.params.get("selector") not in (None, "all") else "",
               "util_auc": util["all"], "emp_eps": lira.empirical_epsilon(s_pool, l_pool),
               "vuln_mean": float(np.nanmean(v))}
        for g, val in util.items():
            if g != "all":
                row[f"util_auc[{g}]"] = val
        for (g, metric), (mu, sd) in rep.items():
            row[f"{metric}[{g}]" if g != "all" else metric] = mu
            if g == "all":
                row[f"{metric}_sd"] = sd
        for g, m in g_ev.items():
            row[f"vuln_mean[{g}]"] = float(np.nanmean(v[m]))
        if d.name != "none":
            base = vulns["none"]
            ok = np.isfinite(base) & np.isfinite(v)
            row["vuln_spearman_vs_none"] = float(spearmanr(base[ok], v[ok]).statistic)
            top = max(1, int(0.01 * ok.sum()))
            b_top = set(np.argsort(-np.where(ok, base, -np.inf))[:top])
            d_top = set(np.argsort(-np.where(ok, v, -np.inf))[:top])
            row["top1pct_overlap_vs_none"] = len(b_top & d_top) / top
        rows.append(row)
        log(f"[{i + 1}/{len(defenses)}] {d.name:28s} util AUROC {util['all']:.3f}  attack AUC {row['auc']:.3f}  "
            f"TPR@1% {row['tpr@0.01']:.3f}  TPR@0.1% {row['tpr@0.001']:.4f}  ({time.time() - t0:.0f}s)")
        pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)

    np.savez_compressed(out / "vulnerability.npz", attr=v_attr, **vulns)
    pd.DataFrame({"group_" + c: ds.groups.iloc[ev][c].to_numpy() for c in ds.groups.columns}).to_csv(
        out / "eval_groups.csv", index=False)
    log(f"done -> {out}")


if __name__ == "__main__":
    main()
