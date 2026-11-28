"""Likelihood Ratio Attack (Carlini et al., 2022), online variant with global variance.

Setup: M models, each trained on a random half of a pool of N records (`member[m, i]`).
Each model in turn plays the target; the other M-1 are the attacker's shadow models.
`phi[m, i]` is the logit-scaled confidence model m assigns to record i's true label.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta, norm
from sklearn.metrics import roc_auc_score, roc_curve


def phi_from_logits(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """log(p_true / (1 - p_true)) for a binary classifier with logit z."""
    return np.where(y == 1, z, -z)


def _fit(phi, member):
    m = member.astype(float)
    n_in, n_out = m.sum(0), (1 - m).sum(0)
    mu_in = (phi * m).sum(0) / np.maximum(n_in, 1)
    mu_out = (phi * (1 - m)).sum(0) / np.maximum(n_out, 1)
    sd_in = np.sqrt((((phi - mu_in) ** 2) * m).sum() / max(m.sum() - phi.shape[1], 1))
    sd_out = np.sqrt((((phi - mu_out) ** 2) * (1 - m)).sum() / max((1 - m).sum() - phi.shape[1], 1))
    valid = (n_in > 0) & (n_out > 0)
    return mu_in, mu_out, sd_in, sd_out, valid


def target_scores(phi, member, t):
    others = np.arange(len(phi)) != t
    mu_in, mu_out, sd_in, sd_out, valid = _fit(phi[others], member[others])
    x = phi[t]
    score = norm.logpdf(x, mu_in, sd_in) - norm.logpdf(x, mu_out, sd_out)
    return score, member[t], valid


def vulnerability(phi, member):
    """Per-record separability of in vs. out confidence, using all models:
    (mu_in - mu_out) / pooled sd. Higher = easier to tell whether the record was trained on."""
    mu_in, mu_out, sd_in, sd_out, valid = _fit(phi, member)
    v = (mu_in - mu_out) / np.sqrt((sd_in ** 2 + sd_out ** 2) / 2)
    return np.where(valid, v, np.nan)


def roc_stats(scores, labels, fprs=(0.001, 0.01)):
    if labels.all() or (~labels).all():
        return {"auc": np.nan, **{f"tpr@{f:g}": np.nan for f in fprs}}
    fpr, tpr, _ = roc_curve(labels, scores)
    out = {"auc": roc_auc_score(labels, scores)}
    for f in fprs:
        out[f"tpr@{f:g}"] = tpr[np.searchsorted(fpr, f, side="right") - 1]
    return out


def attack_report(phi, member, group_masks: dict[str, np.ndarray], fprs=(0.001, 0.01)):
    """LiRA metrics with each model as the target in turn.

    Overall: per-target AUC and TPR@FPR, reported as mean and sd over targets.
    Per group: ONE attacker for everyone. For each target the threshold is set on the
    overall non-members to give FPR f; we then count, pooled over targets, how many of the
    group's members it catches (group TPR) and how many of the group's non-members it
    wrongly flags (group FPR). Group AUC is threshold-free, averaged over targets.
    Also returns pooled scores/labels for the empirical epsilon estimate."""
    M, N = phi.shape
    S, L, V = zip(*(target_scores(phi, member, t) for t in range(M)))
    out = {}
    per_t = [roc_stats(S[t][V[t]], L[t][V[t]], fprs) for t in range(M)]
    for k in per_t[0]:
        vals = np.array([r[k] for r in per_t], float)
        out[("all", k)] = (np.nanmean(vals), np.nanstd(vals))
    for g, gm in group_masks.items():
        tp = dict.fromkeys(fprs, 0); fp = dict.fromkeys(fprs, 0)
        pos = neg = 0
        aucs = []
        for t in range(M):
            v = V[t]
            s, lab, gmask = S[t][v], L[t][v], gm[v]
            neg_sorted = np.sort(s[~lab])[::-1]
            for f in fprs:
                thr = neg_sorted[min(int(f * len(neg_sorted)), len(neg_sorted) - 1)]
                hit = s > thr
                tp[f] += int((hit & lab & gmask).sum())
                fp[f] += int((hit & ~lab & gmask).sum())
            pos += int((lab & gmask).sum()); neg += int((~lab & gmask).sum())
            if 0 < (lab & gmask).sum() < gmask.sum():
                aucs.append(roc_auc_score(lab[gmask], s[gmask]))
        out[(g, "auc")] = (float(np.mean(aucs)) if aucs else np.nan, float(np.std(aucs)) if aucs else np.nan)
        for f in fprs:
            out[(g, f"tpr@{f:g}")] = (tp[f] / max(pos, 1), np.nan)
            out[(g, f"fpr@{f:g}")] = (fp[f] / max(neg, 1), np.nan)
        out[(g, "n_neg_pooled")] = (neg, np.nan)
    pooled_s = np.concatenate([S[t][V[t]] for t in range(M)])
    pooled_l = np.concatenate([L[t][V[t]] for t in range(M)])
    return out, pooled_s, pooled_l


def empirical_epsilon(scores, labels, alpha=0.05, n_thresh=400):
    """Lower bound on epsilon implied by the attack (delta = 0), using Clopper-Pearson
    bounds on TPR/FPR. The threshold is chosen on the same data, so this is optimistic
    for the attacker; treat it as a summary statistic, not an audit."""
    order = np.argsort(-scores)
    lab = labels[order].astype(bool)
    tp, fp = np.cumsum(lab), np.cumsum(~lab)
    P, Nn = lab.sum(), (~lab).sum()
    # log-spaced ranks so the low-FPR tail (where epsilon peaks) is covered densely
    idx = np.unique(np.geomspace(1, len(lab), n_thresh).astype(int) - 1)
    tp, fp = tp[idx].astype(float), fp[idx].astype(float)
    fn, tn = P - tp, Nn - fp
    with np.errstate(divide="ignore", invalid="ignore"):
        tpr_lo = beta.ppf(alpha / 2, tp, P - tp + 1)
        fpr_hi = beta.ppf(1 - alpha / 2, fp + 1, Nn - fp)
        tnr_lo = beta.ppf(alpha / 2, tn, Nn - tn + 1)
        fnr_hi = beta.ppf(1 - alpha / 2, fn + 1, P - fn)
        e = np.concatenate([np.log(tpr_lo / fpr_hi), np.log(tnr_lo / fnr_hi)])
    e = e[np.isfinite(e)]
    return float(max(e.max(), 0.0)) if len(e) else 0.0
