#!/usr/bin/env bash
# Runs one experiment setting for both datasets and seeds 0-2, then aggregates.
#   scripts/run_grid.sh tuned     # base model trained 5 epochs, pools of 10k
#   scripts/run_grid.sh small     # small cohort: pools of 3k (1.5k training patients per model)
#   scripts/run_grid.sh overfit   # base model trained 40 epochs
set -u
cd "$(dirname "$0")/.."
setting=$1
COMMON=(--k 5,15 --modes noise --strengths 0.5,1,2,4 --random-draws 3 --l2 0.001,0.01,0.03,0.1 --dp-eps 8,4,2,1)
case $setting in
  tuned)   EXTRA=(--base-epochs 5 --epochs 3,10,20) ;;
  small)   EXTRA=(--base-epochs 5 --epochs 3,10,20 --pool 3000) ;;
  overfit) EXTRA=(--base-epochs 40 --epochs 20,10,5,3) ;;
  *) echo "unknown setting $setting"; exit 1 ;;
esac
mkdir -p logs
for seed in 0 1 2; do
  for d in diabetes130 wids2020; do
    tag=v3${setting}_s$seed
    .venv/bin/python scripts/run_experiment.py --dataset $d --tag $tag --seed $seed "${COMMON[@]}" "${EXTRA[@]}" \
      > logs/${d}_$tag.out 2> logs/${d}_$tag.err || echo "FAILED $d $tag"
  done
done
for d in diabetes130 wids2020; do
  .venv/bin/python scripts/analyze.py --out results/${d}_v3${setting} results/${d}_v3${setting}_s{0,1,2} 2>/dev/null
done
echo "finished $setting"
