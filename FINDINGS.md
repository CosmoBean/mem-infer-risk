# Findings

This file has two parts:

- [Part A](#part-a-exposure-study-results-changed-proposal) covers the changed proposal, `18813-Project Proposal (exposure study).md`. Its results are in `results/*_v4{val,small}`, produced by `scripts/run_grid_v4.sh`.
- [Part B](#part-b-feature-targeted-perturbation-revised-proposal) is the earlier analysis of the revised proposal (`results/*_v3*`). It answers RQ1 and RQ2 and is kept unchanged below.

## Part A: exposure-study results (changed proposal)

Status as of 2026-11-28. The grid covers both datasets × 2 cohort sizes × 3 seeds:

- **val:** 10k-patient pools, about 5k training patients per model.
- **small:** 3k-patient pools, about 1.5k training patients per model.

Each configuration was attacked with 16 models. Values are means over seeds. The base model's epoch count is now picked on a validation split of the attribution pool: 3 or 5 epochs depending on dataset and seed.

### TL;DR

1. **H3 is not supported. Protecting only the records predicted to be most vulnerable does not beat uniform defenses.** It was tested two ways: clipping the per-record gradient norm (no noise), and label smoothing.
   - **Clipping:** at matched AUROC, record-targeted clipping is never better than L2 weight decay in any of the four dataset × cohort cells.
   - **Learned selector vs simpler rules:** on WiDS, flagging records with the learned vulnerability model beats clipping all positives or clipping every record by 0.001–0.004 TPR. Example: at AUROC 0.821 on WiDS with a 10k pool, the learned selector gets 0.012, all positives 0.016, and every record 0.013. On Diabetes it is equal or slightly worse. Either way, it stays behind L2.
   - **Label smoothing:** targeted smoothing has no effect on the attack. Smoothing every record, or a random subset, *increases* leakage, up to TPR 0.070 vs 0.029 on WiDS-small.
2. **Why, in one line: the records that leak are the records that teach.** The vulnerability model's top 9% of records are 93–99% positive-outcome patients. Suppressing what the model learns from them suppresses learning of the task itself. Protection cannot be concentrated on them without paying in AUROC, which is the privacy–utility trade-off in miniature. This also explains Part B's result: what leaks is the record's outcome, not its features.
3. **Positives in minority groups are too few to matter for the overall attack.** That subset is 2–3% of records. Clipping only them barely moves the overall attack TPR (WiDS-small 0.028 vs 0.029). Most leaking positives are in majority groups.
4. **Cohort size changes which uniform defense is cheapest.** The table below gives the AUROC change needed to bring attack TPR@1% to 0.012 or less (chance is 0.010), with the Other-race and White breakdown.

| cell | L2 | DP-SGD | all-features noise | record-targeted clip |
|---|---|---|---|---|
| Diabetes, 10k pool | **−0.010** (Other +0.006, White −0.011) | −0.025 | −0.022 | −0.026 |
| Diabetes, 3k pool | −0.025 (Other +0.009, White −0.022) | −0.053 | −0.026 | −0.050 (all records: **−0.011**) |
| WiDS, 10k pool | **−0.004** (Other −0.006, White −0.004) | −0.034 | −0.025 | −0.048 |
| WiDS, 3k pool | −0.060 (Other −0.082, White −0.057) | −0.092 (Other −0.127, White −0.087) | **−0.039** (Other −0.047, White −0.038) | not reached (lowest TPR 0.013) |

   With moderate cohorts, L2 is nearly free. With a small cohort, every defense costs a lot. On WiDS the cheapest option is training-time noise on all features. Clipping every record (no noise) is cheapest on Diabetes.
5. **Who pays (RQ3):** on WiDS-small, every defense costs the Other-race group more AUROC than White patients.
   - DP-SGD: 1.46× as much (−0.127 vs −0.087).
   - L2: 1.44×.
   - All-features noise: 1.24×.

   So the disparity is not unique to DP. The defense with the smallest overall cost also has the smallest gap. On Diabetes the Other-race group does *not* pay more: L2 slightly improves its AUROC. That group has only about 30 positives pooled over 3 seeds in the 3k Diabetes setting, so treat per-group Δ for it as noisy.
6. **Extending the L2 grid changes an earlier claim.** Part B said L2 cannot reach chance on WiDS-small. With wd = 0.3 it does: TPR 0.011 at AUROC 0.783, a cost of −0.060. That is still cheaper than DP-SGD at ε = 8 (−0.092).

### What this means for the report

- **RQ1** (who is exposed): answered in Part B. Positive-outcome patients are about 10× more exposed, and positives in small groups more so.
- **RQ2** (where leakage comes from): the outcome label and the record, not features. SHAP feature targeting fails (Part B).
- **RQ3** (targeted vs uniform):
  - Targeting fails at both granularities, and for the same reason: the leaking signal is the task signal.
  - The best protection is cheap uniform regularization when cohorts are moderate.
  - In small cohorts, some protection cost is unavoidable and lands harder on the Other-race group under every defense. The least costly defense also has the smallest gap.

This is a coherent negative-plus-explanation result that answers all three proposal questions. The submitted proposal's SHAP idea is tested, fails, and the study explains why.

### Caveats specific to Part A

- **Epoch counts vary by seed.** Validation picks 3 or 5 epochs depending on the seed, so "base model" means the validated model for that seed. Some seeds' epochs sweep therefore includes the other count.
- **Clipping hyperparameters:** the clipping norms (1, 0.3, 0.1, 0.03) were not tuned per dataset. Larger norms might give a gentler curve, but at C = 1 targeted clipping is already no better than L2.
- **Smoothing increases leakage.** We report this, but did not investigate the mechanism. A likely cause: smoothed targets make a member's confidence pattern *more* distinctive relative to the shadow distribution.
- **Same attack as Part B:** LiRA with global variance and 16 models.

### Reproduce

```bash
scripts/run_grid_v4.sh val && scripts/run_grid_v4.sh small     # ~40 min total on an M4 Pro
```

Summaries: `results/<dataset>_v4{val,small}/summary.md`. The record-targeted sections and the "Who pays" tables are new. The plots are `pareto_records_{clip,smooth}.png`.

---

## Part B: feature-targeted perturbation (revised proposal)


Status as of 2026-11-28. Every number comes from `results/` (regenerate with `scripts/run_grid.sh` and `scripts/analyze.py`). Unless stated otherwise, values are means over 3 seeds, each seed with 16 attacked models.

## TL;DR

1. **The proposed defense does not work as intended.** At matched task AUROC, perturbing the top-k SHAP features loses to a data-only rarity heuristic at 35 of 48 operating points (ties 10, wins 3). On WiDS it is worse than or tied with *picking k features at random* at 23 of 24 points. Plain L2 weight decay beats it at 43 of 48 points.
2. **Why it fails:** membership vulnerability lives in the **outcome label and the individual record, not in features**. A regressor trying to predict per-record vulnerability from features alone reaches R² of −0.002 to 0.034 on Diabetes-130 and 0.06–0.23 on WiDS. Adding the label raises R² to 0.30–0.79. Positive (readmitted / died) patients are about 10× more exposed than negatives and make up 88–97% of the top 1% most vulnerable records. SHAP-on-vulnerability therefore ends up ranking task-predictive features, and noising those costs utility without removing the leak.
3. **Who is exposed is a fairness story.** Among positive patients, some smaller demographic subgroups are measurably more vulnerable. In the tuned runs, Other-race and under-50 positives have higher vulnerability than White and 70+ positives on both datasets, with non-overlapping 95% CIs. Black positives are elevated less consistently. At a single global attacker threshold, the undefended model also *falsely* flags Other-race, Black and under-50 non-members more often.
4. **Standard defenses mostly close this gap, but not for free in small cohorts.** With a 10k-patient pool (about 5k training patients per model), well-chosen L2 weight decay brings the attack to near chance at roughly unchanged AUROC. Diabetes at wd 0.01 gives TPR@1%FPR 0.010 (chance is 0.010) and AUROC 0.626 vs 0.622; WiDS at wd 0.03 gives 0.012 and 0.865 vs 0.858. With a 3k pool (1.5k training patients) on WiDS, the strongest L2 tried still leaves TPR 0.019. DP-SGD gets to chance, but at ε = 8 it costs 0.09 AUROC overall and 0.13 for the Other-race group.

**Recommendation:** pivot the project from "SHAP-targeted perturbation as a defense" to **"Who is exposed to membership inference in clinical prediction, and do standard defenses protect them equally?"**. The SHAP defense becomes a well-controlled negative result with an explanation. Details are in [How this fits the project](#how-this-fits-the-project).

---

## What was built

| Piece | File | Notes |
|---|---|---|
| Data loaders | `src/mir/data.py` | **Diabetes-130:** first encounter per patient, 69,987 patients, 46 features, 30-day readmission, 9.0% positive. **WiDS 2020:** 91,713 ICU stays, 104 features, hospital death, 8.6% positive. Groups: race, sex, age band. |
| Encoder | `src/mir/encode.py` | Standardized numerics plus missing indicators; one-hot categoricals with an "other" slot. Fit on the attribution split only. |
| Target model | `src/mir/train.py` | 2×256 MLP, Adam. DP-SGD via Opacus (RDP, δ = 1e-5, clip 1.0). |
| Attack | `src/mir/lira.py` | Online LiRA (Carlini et al. 2022): global variance, each of M models in turn is the target and the other M−1 are shadows. Reports TPR at 0.1% and 1% FPR, AUC, and empirical ε (Clopper–Pearson). Per-group TPR/FPR at **one global threshold**. |
| Vulnerability attribution | `src/mir/attribution.py` | Per-record vulnerability = (μ_in − μ_out)/σ. XGBoost g(x, y) ≈ vulnerability, explained with SHAP. Baselines: permutation importance, rarity (mean surprisal), random k (3 draws). The label is an input to g but is never ranked. |
| Defenses | `src/mir/defenses.py`, `scripts/run_experiment.py` | Targeted noise on top-k features (Gaussian / randomized response, training only), quantization variant, all-features noise, L2, fewer epochs, DP-SGD ε ∈ {8, 4, 2, 1}. The adaptive attacker trains its shadows with the same defense. |
| Splits | `run_experiment.py` | Patient-disjoint: test (10k), attribution pool, evaluation pool. Rankings come only from attribution-pool models. Defenses are evaluated on a fresh evaluation pool, which avoids the circularity of picking features and measuring on the same records. |
| Analysis | `scripts/analyze.py`, `scripts/vuln_breakdown.py`, `scripts/run_grid.sh` | Multi-seed aggregation, matched-utility tables, Pareto plots, group tables, bootstrap CIs. |

Three training regimes, each run with seeds 0–2 on both datasets:

- **tuned:** 5 epochs, 10k-patient pool. A reasonably trained model.
- **small:** 5 epochs, 3k-patient pool. A small-cohort study.

Each model trains on a random half of the pool, so the pool sizes correspond to about 5k and 1.5k training patients.
- **overfit:** 40 epochs, 10k pool. A deliberately leaky model, the regime most MIA papers report.

A full grid of 18 runs takes about 1.5 hours on the M4 Pro.

---

## Result 1: undefended leakage is real but modest unless the model overfits

TPR at 1% FPR (chance = 0.010) and task AUROC, mean ± sd over 3 seeds.

| setting | Diabetes-130 AUROC | Diabetes-130 TPR@1% | WiDS AUROC | WiDS TPR@1% |
|---|---|---|---|---|
| tuned (5 ep, 10k) | 0.622 ± 0.007 | 0.021 ± 0.001 | 0.858 ± 0.000 | 0.033 ± 0.003 |
| small (5 ep, 3k) | 0.611 ± 0.005 | 0.023 ± 0.002 | 0.843 ± 0.007 | 0.029 ± 0.003 |
| overfit (40 ep, 10k) | 0.567 ± 0.006 | 0.098 ± 0.005 | 0.823 ± 0.003 | 0.084 ± 0.003 |

The overfit models leak about 10× chance *and* generalize worse. Leakage in this setting is a symptom of a badly regularized model, not a price paid for accuracy.

## Result 2: SHAP-targeted perturbation is dominated

**Matched-utility comparison.** Take each SHAP top-k setting. For every other defense, find the lowest attack TPR@1% it reaches at any setting whose task AUROC is within 0.002 of the SHAP point. Representative rows (full tables are in each `summary.md`):

| dataset / setting | SHAP point (AUROC) | SHAP | random | rarity | all-features | L2 | DP-SGD |
|---|---|---|---|---|---|---|---|
| Diabetes tuned, k=5, s=2 | 0.613 | 0.014 | 0.017 | **0.012** | 0.013 | **0.010** | n/a |
| WiDS tuned, k=5, s=1 | 0.854 | 0.031 | 0.023 | 0.022 | 0.033 | **0.012** | n/a |
| WiDS tuned, k=15, s=1 | 0.850 | 0.028 | 0.018 | 0.016 | 0.022 | **0.012** | n/a |
| Diabetes overfit, k=5, s=1 | 0.557 | 0.061 | 0.055 | 0.022 | 0.028 | **0.010** | **0.010** |
| WiDS overfit, k=5, s=1 | 0.819 | 0.078 | 0.056 | 0.051 | 0.024 | **0.012** | **0.011** |
| WiDS small, k=15, s=1 | 0.838 | 0.025 | 0.021 | **0.017** | 0.020 | 0.019 | n/a |

"n/a" means DP-SGD never reached that AUROC.

Scoreboard over all 48 SHAP operating points: 2 datasets × 3 regimes × k ∈ {5, 15} × 4 strengths. Each entry is the number of points where SHAP wins / ties / loses; a tie is within ±0.0015 TPR.

| SHAP vs | wins | ties | losses |
|---|---|---|---|
| rarity top-k | 3 | 10 | **35** |
| random k (mean of 3 draws) | 19 | 8 | 21 |
| permutation-importance top-k | 13 | 25 | 10 |
| all-features noise | 12 | 16 | 20 |
| L2 weight decay | 1 | 4 | **43** |

- **Rarity beats SHAP.** Its 3 wins are all Diabetes tuned k=15 at strengths 0.5–2, with margins of 0.002–0.007.
- **SHAP vs random depends on the dataset.** On Diabetes, SHAP is usually slightly better than random in the tuned and small runs, by 0.002–0.004 at most points; a few points are ties. On WiDS it is worse than or tied with random at 23 of 24 points, by up to 0.04 in the overfit runs. That is where SHAP selects the strongly predictive severity scores.
- **L2 wins nearly everywhere.** The margin is 2× or more at 19 of 48 points (up to 7.6×), and 1.1–1.5× at most others. Its only loss is WiDS-small k=15 at strength 4 (SHAP 0.017 vs L2 0.019), where L2 cannot reach chance.
- **SHAP is not better than perturbing all features**, and it is roughly equivalent to permutation importance on the same surrogate. Targeting by the attribution surrogate buys nothing systematic.
- **Quantization** (the variant that also coarsens features at inference) was ineffective on both datasets in the overfit seed-0 run (`results/*_v2`). WiDS SHAP-k5-quant: TPR 0.083–0.087 vs base 0.081. It was dropped from the multi-seed grid.

**Why SHAP picks the wrong features.** SHAP's top features are the clinically predictive ones: Diabetes `diag_1/2/3`, `medical_specialty`, `num_medications`; WiDS severity scores and labs. Noising them hurts AUROC fast. It does not remove what LiRA exploits: the model's confidence on *this particular patient's label*, which is highest for rare positives. The SHAP rankings are also unstable across seeds. On Diabetes tuned, the top-5 shares only `diag_3` across all three seeds, which matches the near-zero R² from features alone.

## Result 3: vulnerability is about the label and the record, not the features

| | Diabetes tuned | Diabetes small | WiDS tuned | WiDS small | Diabetes overfit | WiDS overfit |
|---|---|---|---|---|---|---|
| R²(g), features only | 0.001 | −0.002 | 0.153 | 0.058 | 0.034 | 0.227 |
| R²(g), features + label | 0.299 | 0.330 | 0.470 | 0.459 | 0.792 | 0.712 |

Base-model vulnerability, 3 seeds pooled, 95% bootstrap CI (`results/vulnerability_breakdown_v3.md`):

| | Diabetes tuned | WiDS tuned |
|---|---|---|
| label = 0 | 0.10 [0.09, 0.10] | 0.13 [0.12, 0.13] |
| label = 1 | 1.01 [0.98, 1.03] | 1.41 [1.37, 1.44] |
| positive share of top-1% most vulnerable | 87.7% (base rate 8.9%) | 97.0% (base rate 8.9%) |

## Result 4: within positives, rare subgroups are more exposed

Mean vulnerability of **positive-label** patients, tuned base model, 3 seeds pooled (95% CI):

| group | Diabetes-130 | WiDS |
|---|---|---|
| White | 0.97 [0.94, 1.00] | 1.37 [1.33, 1.42] |
| Black | 1.08 [1.01, 1.14] | 1.56 [1.42, 1.71] |
| Other race | **1.37 [1.20, 1.55]** | **1.58 [1.42, 1.74]** |
| age < 50 | **1.27 [1.16, 1.38]** | **1.77 [1.64, 1.91]** |
| age 50–69 | 1.05 [1.01, 1.10] | 1.48 [1.40, 1.55] |
| age 70+ | 0.91 [0.87, 0.94] | 1.27 [1.23, 1.32] |

Negatives are an order of magnitude less vulnerable in every group (0.06–0.17). WiDS negatives do show a *reverse* age gradient: under-50 is 0.06 [0.05, 0.08] and 70+ is 0.16 [0.15, 0.17]. Old survivors and young decedents are both atypical outcomes for their age.

In the small-cohort runs the pattern is noisier, because only 30–131 positives per minority group are pooled:

- Other-race positives remain the most vulnerable group on both datasets: Diabetes 1.60 [1.35, 1.88] vs White 1.06 [1.01, 1.10]; WiDS 1.72 [1.37, 2.08] vs 1.31 [1.23, 1.39].
- On Diabetes, the age gradient holds: under-50 1.36 [1.23, 1.51] vs 70+ 1.02 [0.96, 1.07].
- WiDS-small Black positives fall *below* White: 1.22 vs 1.31, with overlapping CIs.

The interpretation is that a patient is exposed when their outcome is atypical *for their subgroup*. The model must memorize these patients: young patients who are readmitted or die, old ICU survivors to a lesser degree, and positives from small race groups. The Black-patient result is not robust and should not be headlined.

At one global attacker threshold, the undefended tuned Diabetes model also produces more **false accusations** for minority non-members. FPR is 0.022 for Other race and 0.012 for Black, vs 0.009 for White; TPR is 0.032 vs 0.019. Under-50 non-members are also over-flagged (FPR 0.015 vs 0.008 for 70+), so the effect follows group size and atypicality, not race alone. L2 0.01 removes the Other-race gap (TPR and FPR both 0.010) but not the Black gap (FPR 0.013 vs 0.009). DP-SGD at ε=8 removes both (Black 0.010, White 0.010).

## Result 5: standard defenses, and who pays for them

Attack TPR@1% / task AUROC, per group. Chance TPR is 0.010.

**10k-patient pool (tuned):** regularization is nearly a free lunch.

| | Diabetes overall | Diabetes Other race | WiDS overall | WiDS Other race | WiDS White |
|---|---|---|---|---|---|
| none | 0.021 / 0.622 | 0.032 / 0.647 | 0.033 / 0.858 | 0.042 / 0.859 | 0.032 / 0.854 |
| L2 0.01 | 0.010 / 0.626 | 0.010 / 0.679 | 0.015 / 0.868 | 0.017 / 0.878 | 0.014 / 0.864 |
| L2 0.03 | 0.010 / 0.617 | 0.010 / 0.668 | 0.012 / 0.865 | 0.011 / 0.872 | 0.011 / 0.862 |
| DP-SGD ε=8 | 0.011 / 0.607 | 0.010 / 0.658 | 0.012 / 0.834 | 0.010 / 0.837 | 0.011 / 0.831 |
| DP-SGD ε=1 | 0.010 / 0.577 | 0.011 / 0.627 | 0.010 / 0.737 | 0.010 / **0.701** | 0.010 / 0.739 |

**3k-patient pool (small):** the trade-off becomes real, and it is uneven.

| | WiDS overall | WiDS Other race | WiDS White | WiDS age <50 |
|---|---|---|---|---|
| none | 0.029 / 0.843 | 0.042 / 0.838 | 0.028 / 0.840 | 0.027 / 0.895 |
| L2 0.1 (strongest) | 0.019 / 0.837 | 0.023 / 0.830 | 0.019 / 0.836 | 0.020 / 0.892 |
| DP-SGD ε=8 | 0.011 / 0.751 | 0.007 / **0.712** (−0.126) | 0.011 / 0.753 (−0.087) | 0.012 / 0.784 (−0.111) |
| DP-SGD ε=2 | 0.010 / 0.597 | 0.006 / 0.543 | 0.010 / 0.604 | 0.009 / 0.579 |

Takeaways:

- In the 10k-pool cohort, the right weight decay brings the attack to near chance at about the same AUROC: Diabetes 0.01, WiDS 0.03. It does not reach chance uniformly:
  - WiDS L2 0.01 still leaves TPR 0.015, and 0.017 for the Black, Other and under-50 groups.
  - Diabetes L2 0.03 costs a little AUROC (0.617 vs 0.622).

  Any MIA-defense paper should use this baseline, and the original proposal omitted it.
- In the 3k-pool WiDS cohort, L2 does not reach chance within the grid tried (TPR still falling at wd 0.1, so a larger wd is worth trying). The Other-race group keeps the highest TPR (0.023). DP-SGD reaches chance but costs the Other-race group about 1.5× the AUROC that White patients lose. That replicates the disparate-impact pattern of Bagdasaryan et al. (2019) on a clinical task. The per-group AUROC for Other race has large seed variance (about 1.4k pooled non-members and 40 pooled positives across 3 seeds), so state this as a trend that needs more seeds.
- With 3k patients, Diabetes-130 DP-SGD leaves a model near chance utility (AUROC 0.52–0.56), so DP is not viable at that size.

---

## How this fits the project

The original proposal asked three questions: (a) which features drive membership leakage, (b) can we protect them selectively at lower utility cost than DP, and (c) is the protection fair across groups?

- **(a)** The honest answer is *no features do in a way that generalizes*. Leakage concentrates on records with atypical outcomes, which this pipeline measures cleanly. Explaining the vulnerability surrogate with SHAP is still useful as a diagnostic, because its low features-only R² *is* the evidence.
- **(b)** No. Targeted perturbation is beaten by rarity selection and plain L2, is no better than all-features noise, and on WiDS is worse than random selection. This is a clean negative result with matched-utility comparisons, three seeds, an adaptive attacker and patient-disjoint attribution and evaluation splits, which addresses most reviewer concerns about rigor.
- **(c)** This becomes the core of the project and has positive results: per-group vulnerability gradients, false-accusation disparity at a global threshold, and DP's uneven utility cost in small cohorts. The robust parts are the Other-race and age findings. The Black-patient results vary by dataset and cohort size.

### Suggested reframing for the final report

> *Membership inference risk in clinical prediction concentrates on patients whose outcomes are rare for their demographic group. We show that (1) feature-level defenses guided by SHAP attributions are dominated by simple baselines because vulnerability is label- and record-driven, (2) properly tuned weight decay brings the attack near chance in moderately sized cohorts at little or no utility cost, and (3) in small cohorts, where regularization alone is insufficient, DP-SGD's utility cost falls disproportionately on under-represented groups.*

This keeps the Responsible-AI framing (privacy × fairness), uses everything already built, and makes for a more defensible paper than "our defense beats DP", which it does not.

### Possible extension (if time allows)

A **label- or record-aware defense** targets what actually leaks. Two simple options:

- Up-weight or augment rare positive patients within each subgroup.
- Per-sample gradient clipping only for the minority outcome class.

Either one could be evaluated in the small-cohort WiDS setting, where there is headroom between L2 (TPR 0.019) and DP (utility −0.09). This is optional. The study stands without it.

---

## Limitations to state in the report

- **Fewer epochs is not true early stopping:** no validation-based stopping. The "tuned" base used 5 epochs, chosen by looking at test AUROC on seed 0, which is mild selection on the test set. A clean version would pick epochs on a validation split carved from the attribution pool.
- **Noise strength across feature types:** numeric Gaussian noise of s·std and categorical randomized response with p = s/(1+s) are not equal "amounts" of perturbation. We sidestep this by comparing on Pareto curves rather than at equal s.
- **Missingness is untouched:** noise perturbs values but not missing indicators. In WiDS, missingness patterns are informative and may carry some membership signal that noise cannot remove.
- **Group definitions:** WiDS "Other/Unknown" ethnicity is treated as unknown and excluded from group tables. Diabetes '?' race is treated the same way. Small groups (Diabetes Other race: about 84 positives per pooled set) have wide CIs.
- **One attack family:** only LiRA with global variance. Per-example variance with more shadows would be stronger. The defenses' near-chance results should be read as "against this attack at M = 16".
- **One architecture:** an MLP. Gradient-boosted trees are standard for tabular clinical data and might leak differently.
- **Single test set per seed:** utility CIs reflect seed variance, not test-set sampling.

## Next steps for the final report

1. Fix epochs selection to use a validation split, and rerun the tuned and small grids (about 1 h).
2. Add 2–3 more seeds to the small-cohort grid to tighten the per-group DP utility gap and the minority-group vulnerability CIs, the key fairness claims. Extend L2 to wd 0.3 and 1.0 in the small setting.
3. Optional: run the attack on an XGBoost target model to show generality.
4. Optional: the label-aware defense above.
5. Figures for the paper:
   - Pareto plots for WiDS small and Diabetes overfit (`results/*/pareto_k*_noise.png`).
   - A bar chart of vulnerability by group × label.
   - A per-group AUROC drop under DP.

## Reproduce

```bash
source .venv/bin/activate
scripts/run_grid.sh tuned     # also: small, overfit  (~30 min each)
python scripts/vuln_breakdown.py results/wids2020_v3tuned_s{0,1,2}
```
