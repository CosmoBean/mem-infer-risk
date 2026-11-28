Reducing Membership Inference Risk in Clinical Prediction

Technical Project

Sri Datta Bandreddi   	Rohan Narasimha

## Problem Setting

Hospitals train models on patient records to predict readmission, deterioration, and future care needs. These models can retain information about the specific patients they were trained on. An attacker with query access to a model may be able to tell whether a given patient's record was in its training set. This is membership inference (Shokri et al., 2017). In health care, membership alone can be sensitive: if a model was trained only on an HIV cohort, learning that a patient was in its training set reveals that the patient has HIV.

This risk is not spread evenly across patients. Standard training minimizes average loss, so models fit common patient profiles well and fit small groups poorly (Hashimoto et al., 2018). Models tend to memorize rare records, such as unusual diagnoses or extreme lab values, and these records are easier to identify (Long et al., 2018). Prior work finds that membership inference vulnerability differs across demographic subgroups (Kulynych et al., 2022; Zhong et al., 2022). We expect patients from small demographic groups to be more exposed for the same reason.

**Threat model.** We use the standard membership inference setting. A target model *f* is trained on a dataset *D*. The attacker has black-box query access: they submit a patient's record *x* and receive *f*'s predicted probability vector. They also know the true label *y* and the data distribution, and they can draw auxiliary data from the same population to train shadow models. The attacker does not see *f*'s parameters. The attacker's goal is to decide, for a given record (*x*, *y*), whether it was in *D*. This is the same notion of membership that differential privacy (DP) bounds.

## Motivation

Current safeguards fall short in two ways.

1. **De-identification is a rule about releasing data, not about what a trained model reveals.** HIPAA Safe Harbor allows use of a dataset once 18 specified identifiers are removed (45 C.F.R. § 164.514(a)–(b); Cen, 2026c). It places no constraint on a model trained on that data. Such a model can still reveal through its outputs which patients were in its training set.
2. **DP-SGD bounds membership leakage, and its accuracy cost falls hardest on underrepresented groups.** DP-SGD (Abadi et al., 2016) clips each record's gradient and adds noise during training. This gives a formal (ε, δ) guarantee, but it lowers accuracy most for groups that are already underrepresented (Bagdasaryan et al., 2019), including in clinical prediction (Suriyakumar et al., 2021).

Taken together, the patients most exposed to membership inference may be the same patients whose predictions get worst under uniform defenses. A privacy defense should therefore be judged on two outcomes: how much leakage it prevents, and which patients pay for it in accuracy.

## Related Work

**Disparate accuracy under DP.** Several methods aim to reduce DP-SGD's disparate impact. DPSGD-F (Xu et al., 2021) adjusts gradient clipping per group, and DPSGD-Global-Adapt (Esipova et al., 2023) addresses the gradient misalignment that clipping causes. These methods keep a formal guarantee but still add noise to every record's update. They also require group labels during training.

**Protecting only part of the data.** Selective DP (Shi et al., 2022) protects only the sensitive tokens in text. Personalized DP (Jorgensen et al., 2015) and Individualized PATE (Boenisch et al., 2023) give different records different privacy budgets. Like these methods, we spend protection unevenly, but we target features that drive leakage rather than records or tokens.

**Empirical defenses.** Adversarial regularization (Nasr et al., 2018) trains the model to defeat a simultaneous attacker. MemGuard (Jia et al., 2019) perturbs output scores. Ordinary regularization and early stopping also reduce the generalization gap that membership inference exploits.

**Measuring leakage.** The Likelihood Ratio Attack, LiRA (Carlini et al., 2022a), shows that average-case attack AUC understates risk and that the true-positive rate at a low false-positive rate is the meaningful measure. The privacy onion effect (Carlini et al., 2022b) shows that removing the most vulnerable records can expose the next layer of records. Any targeted defense must therefore be re-attacked after it is applied.

**Our position.** Our method gives no formal DP guarantee. It is an empirical defense, and we do not claim an ε for it. Instead we ask whether protection concentrated on the features that drive leakage can match a uniform defense's reduction in attack success at a lower or more evenly shared accuracy cost.

## Research Questions and Hypotheses

- **RQ1 (disparity).** On a tabular clinical task, are records from small demographic groups more vulnerable to membership inference?
  - *H1:* Per-record LiRA vulnerability is higher on average for the smallest groups.
- **RQ2 (attribution).** Can we identify the features that drive per-record vulnerability better than a simple rarity score can?
  - *H2:* Perturbing the top-*k* features ranked by SHAP reduces attack success more than perturbing *k* features ranked by permutation importance, by rarity, or at random.
- **RQ3 (trade-off).** At matched overall accuracy, how does targeted perturbation compare with regularization and DP-SGD in leakage, overall and per group?
  - *H3:* At equal overall AUROC, targeted perturbation gives an equal or smaller accuracy drop for minority groups than DP-SGD.

If a hypothesis fails, we report it. For example, if SHAP does no better than rarity, or if leakage simply moves to other features (the onion effect), those are findings about whether feature-level targeting is worth doing.

## Data and Prediction Task

**Primary dataset:** UCI Diabetes 130-US Hospitals (1999–2008). It has about 100,000 inpatient encounters with 50 features: demographics, admission details, diagnoses, lab tests, and medications. It is openly available under CC BY 4.0.

- **Task:** predict 30-day readmission (binary: readmitted within 30 days vs. not). We measure utility as AUROC and balanced accuracy, overall and per group. Wherever this proposal says "accuracy," it means performance on this task.
- **Groups:** race (the recorded categories, keeping the minority groups large enough for evaluation), sex, and age band.
- **Preprocessing:** the dataset has repeat encounters per patient. We keep one encounter per patient (`patient_nbr`) so that the same person cannot appear as both a member and a non-member.

**Secondary dataset:** WiDS Datathon 2020 (ICU in-hospital mortality, about 91,000 stays). We use it if time allows, to test whether the results carry over to a second clinical task.

No synthetic identifiers are added. Membership inference does not need identifiers; the record itself is what is protected.

## Method

**1. Splits.** We split patients into a target pool (to train the target model *f*; members), a held-out pool (non-members for evaluation), an auxiliary pool (to train shadow models), and an attribution pool (used only for step 3, so the defense is not tuned on evaluation data).

**2. Target model and attack.** *f* is a small MLP, so that DP-SGD can be compared directly. Logistic regression and gradient boosting serve as a sanity check. We attack *f* with LiRA using 16–64 shadow MLPs and get a per-record vulnerability score *s(x)*: the likelihood ratio that *x* was in training.

**3. Vulnerability attribution.** A standard attack takes model outputs as input, not patient features, so SHAP cannot be applied to it directly. We fit a regressor *g(x) ≈ s(x)* on the attribution pool and compute SHAP values for *g* (Lundberg and Lee, 2017). Ranking features by mean |SHAP| gives the top-*k* leakage-driving features. We compare this ranking against permutation importance on *g*, a rarity score (isolation-forest anomaly score), and random selection.

**4. Targeted perturbation.** We perturb only the top-*k* features in the training data, then retrain *f*:
- **Numeric features:** add Gaussian noise *N(0, σ²)* after standardization, or quantize to *b* bins (vector quantization via k-means).
- **Categorical features:** apply randomized response with flip probability *p*, or merge categories with fewer than *m* records into "other."

The same deterministic transforms (quantization, category merging) are applied at inference. Random noise is applied only at training time.

**5. Adaptive re-attack.** We train fresh shadow models with the same defense applied (the attacker knows the defense) and attack again. We test attacker queries both with clean records and with records after the deterministic transforms.

### Why these design choices

Rather than fix each choice by argument, we treat it as a variable and test it:
- **Attribution method:** SHAP vs. permutation importance vs. rarity vs. random.
- **Perturbation type:** Gaussian vs. Laplace noise vs. quantization alone vs. randomized response.
- **Settings:** *k* ∈ {1, 3, 5, 10, all} and the noise strength.

On Gaussian vs. Laplace noise: in formal DP, Laplace gives pure ε-DP calibrated to L1 sensitivity, and Gaussian gives (ε, δ)-DP calibrated to L2 sensitivity, which composes more tightly. Because our method makes no formal guarantee, the choice depends on which noise lowers attack success more for a given utility cost. The ablation measures exactly that. If a different arbitrary choice does as well as ours, the ablation will show it.

## Baselines

All baselines are trained on the same splits with the same MLP architecture:
1. No defense.
2. Random-*k* feature perturbation (same *k*, same perturbation as ours).
3. Perturbation of all features.
4. L2 weight decay with early stopping, swept over strength.
5. DP-SGD (Opacus), swept over ε ∈ {1, 3, 8} with δ = 1/*n*. This baseline has a formal guarantee.
6. Optional, if time allows: DPSGD-F or adversarial regularization.

## Evaluation

- **Utility:** AUROC and balanced accuracy on 30-day readmission, overall and for each group.
- **Privacy:** LiRA true-positive rate at 0.1% and 1% false-positive rate, and attack AUC, overall and for each group. We also report an empirical lower bound on ε derived from the attack's TPR and FPR, as a common scale across defenses. For our method this is a measured bound, not a guarantee.
- **Comparison:** we sweep each defense's strength to trace a privacy–utility curve. We then compare defenses at matched overall AUROC and report the per-group cost and per-group leakage at that point.
- **Uncertainty:** bootstrap 95% confidence intervals, plus at least 3 seeds per configuration. We only report a group's low-FPR numbers if the group has enough non-members to estimate them.
- **Onion check:** after each defense, we report how the per-record vulnerability ranking changes. For example, do previously safe records become the most vulnerable?

## Risks

- **Weak baseline leakage.** Average MIA AUC on regularized tabular models can be close to chance. Reporting LiRA at low FPR mitigates this. If leakage is still small, we also report a deliberately overfit target model to show what the method does when leakage is high.
- **Small subgroups.** Some race categories may be too small for reliable estimates at 1% FPR. We will merge groups or report wide confidence intervals rather than overstate differences.
- **Null result.** If targeted perturbation does no better than random perturbation or L2, that answers RQ2 and RQ3 and is reported as such.

## Milestone Plan

*Dates to be set backward from the final report deadline.*

| Phase | Task |
| :---- | :---- |
| Week 1, first half | Data preprocessing, patient-level splits, target MLP, and utility per group |
| Week 1, second half | LiRA attack and shadow models; per-record vulnerability; RQ1 results |
| Week 2, first half | Vulnerability regressor *g*, SHAP and comparison rankings, targeted perturbation |
| Week 2, second half | Baselines (L2, DP-SGD), adaptive re-attack, sweeps and ablations |
| Week 3 | Matched-accuracy comparison, per-group tables and curves, report |

## Roles and Responsibilities

| Team Member | Responsibilities |
| :---- | :---- |
| Datta | Data preprocessing and splits, target and utility models, baselines (L2, DP-SGD) |
| Rohan | LiRA attack, vulnerability attribution (SHAP and comparisons), targeted perturbation and adaptive re-attack |
| Datta and Rohan | Evaluation, privacy–utility curves, per-group analysis, final report |

## References

Abadi, M., et al. (2016). Deep learning with differential privacy. ACM CCS, 308–318.
Bagdasaryan, E., Poursaeed, O., and Shmatikov, V. (2019). Differential privacy has disparate impact on model accuracy. NeurIPS 32.
Boenisch, F., Mühl, C., Dziedzic, A., Rinberg, R., and Papernot, N. (2023). Have it your way: Individualized privacy assignment for DP-SGD. NeurIPS 36.
Carlini, N., Chien, S., Nasr, M., Song, S., Terzis, A., and Tramèr, F. (2022a). Membership inference attacks from first principles. IEEE S&P.
Carlini, N., Jagielski, M., Zhang, C., Papernot, N., Terzis, A., and Tramèr, F. (2022b). The privacy onion effect: Memorization is relative. NeurIPS 35.
Cen, S. (2026a). Lecture 2: Fairness I (Foundations). 18-813/19-746, Carnegie Mellon University.
Cen, S. (2026b). Lecture 6: Privacy II (Methods). 18-813/19-746, Carnegie Mellon University.
Cen, S. (2026c). Lecture 7: Privacy III (Governance). 18-813/19-746, Carnegie Mellon University.
Esipova, M. S., Ghomi, A. A., Luo, Y., and Cresswell, J. C. (2023). Disparate impact in differential privacy from gradient misalignment. ICLR.
Hashimoto, T., Srivastava, M., Namkoong, H., and Liang, P. (2018). Fairness without demographics in repeated loss minimization. ICML.
Jia, J., Salem, A., Backes, M., Zhang, Y., and Gong, N. Z. (2019). MemGuard: Defending against black-box membership inference attacks via adversarial examples. ACM CCS.
Jorgensen, Z., Yu, T., and Cormode, G. (2015). Conservative or liberal? Personalized differential privacy. IEEE ICDE.
Kulynych, B., Yaghini, M., Cherubin, G., Veale, M., and Troncoso, C. (2022). Disparate vulnerability to membership inference attacks. Proceedings on Privacy Enhancing Technologies, 2022(1), 460–480.
Long, Y., et al. (2018). Understanding membership inferences on well-generalized learning models. arXiv:1802.04889.
Lundberg, S. M., and Lee, S.-I. (2017). A unified approach to interpreting model predictions. NeurIPS 30.
Nasr, M., Shokri, R., and Houmansadr, A. (2018). Machine learning with membership privacy using adversarial regularization. ACM CCS.
Shi, W., Cui, A., Li, E., Jia, R., and Yu, Z. (2022). Selective differential privacy for language modeling. NAACL.
Shokri, R., Stronati, M., Song, C., and Shmatikov, V. (2017). Membership inference attacks against machine learning models. IEEE S&P, 3–18.
Strack, B., et al. (2014). Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records. BioMed Research International. (Diabetes 130-US Hospitals dataset.)
Suriyakumar, V. M., Papernot, N., Goldenberg, A., and Ghassemi, M. (2021). Chasing your long tails: Differentially private prediction in health care settings. ACM FAccT, 723–734.
Xu, D., Du, W., and Wu, X. (2021). Removing disparate impact on model accuracy in differentially private stochastic gradient descent. ACM KDD.
Zhong, D., Sun, H., Xu, J., Gong, N., and Wang, W. H. (2022). Understanding disparate effects of membership inference attacks and their countermeasures. ACM AsiaCCS.
U.S. Dept. of Health and Human Services. 45 C.F.R. § 164.514(a)–(b), De-identification of protected health information.
