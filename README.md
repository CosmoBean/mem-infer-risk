# mem-infer-risk

Membership inference risk in clinical prediction: which features drive leakage, does
protecting only those help, and who pays for it in accuracy. Course project for
18-813 / 19-746 (see `18813-Project Proposal (revised).md`).

**Current results: [FINDINGS.md](FINDINGS.md).** This branch follows the changed proposal, `18813-Project Proposal (exposure study).md`: who is exposed, feature- vs record-level attribution, and targeted vs uniform protection with per-group cost.

The exposure-study grid picks epochs on validation and adds record-targeted defenses. Use `--clip`, `--smooth` and `--select-epochs` to enable them:

```bash
scripts/run_grid_v4.sh val      # 10k-patient pools
scripts/run_grid_v4.sh small    # 3k-patient pools
```

## Setup

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
```

Data (not in git) goes in `data/raw/`:
- `data/raw/diabetes130/diabetic_data.csv`: UCI Diabetes 130-US Hospitals (CC BY 4.0)
- `data/raw/wids2020/training_v2.csv`: WiDS Datathon 2020 on Kaggle (accept the competition rules first)

## Run

```bash
.venv/bin/python scripts/run_experiment.py --dataset diabetes130 --quick   # ~20 s pipeline check
.venv/bin/python scripts/run_experiment.py --dataset diabetes130 --tag v1  # full run
```

Results land in `results/<dataset>_<tag>/`:
- `metrics.csv`: one row per defense (utility AUROC overall and per group, LiRA AUC and TPR at 0.1% / 1% FPR overall and per group, empirical epsilon, per-record vulnerability stats, onion-effect stats)
- `rankings.json`: feature rankings from the attribution phase and the R² of the vulnerability regressor
- `vulnerability.npz`: per-record vulnerability for every defense

Full grid (3 seeds x both datasets; settings `tuned`, `small`, `overfit`; ~30 min each on an M4 Pro), then aggregation:

```bash
scripts/run_grid.sh tuned          # writes results/<dataset>_v3tuned_s{0,1,2} and results/<dataset>_v3tuned/
.venv/bin/python scripts/analyze.py --out results/wids2020_v3tuned results/wids2020_v3tuned_s{0,1,2}
.venv/bin/python scripts/vuln_breakdown.py results/wids2020_v3tuned_s{0,1,2}   # one dataset at a time
```

`analyze.py` writes `summary.md` (standard defenses, perturbation tables, matched-utility tables, per-group tables), `table.csv` and `pareto_k*_noise.png`. `vuln_breakdown.py` prints base-model vulnerability by outcome label x group with bootstrap CIs.

On macOS, joblib may print `resource_tracker ... unknown resource type` tracebacks on stderr when worker processes exit. They don't affect results.

## Pipeline

| Step | Code |
|---|---|
| Load, one row per patient, demographic groups | `src/mir/data.py` |
| Encode (standardize + one-hot) | `src/mir/encode.py` |
| MLP, normal or DP-SGD (Opacus) | `src/mir/train.py` |
| LiRA (online, global variance), per-record vulnerability, empirical epsilon | `src/mir/lira.py` |
| Feature rankings: SHAP / permutation on a vulnerability regressor, rarity, random | `src/mir/attribution.py` |
| Targeted perturbation (noise or quantization) and other defenses | `src/mir/defenses.py` |
| Orchestration (attr pool -> rankings, eval pool -> every defense) | `scripts/run_experiment.py` |
