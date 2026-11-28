#!/usr/bin/env bash
# Exposure-study grid: epochs chosen on a validation split, feature- and record-targeted defenses.
#   scripts/run_grid_v4.sh val     # 10k-patient pools (~5k training patients per model)
#   scripts/run_grid_v4.sh small   # 3k-patient pools (~1.5k training patients per model)
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
setting=$1
COMMON=(--select-epochs 3,5,10,20 --epochs 3,5,10,20 --l2 0.001,0.01,0.03,0.1,0.3 --dp-eps 8,4,2,1
        --k 5 --modes noise --strengths 1,2,4 --random-draws 2
        --clip 1,0.3,0.1,0.03 --smooth 0.1,0.3,0.6)
case $setting in
  val)   EXTRA=() ;;
  small) EXTRA=(--pool 3000) ;;
  *) echo "unknown setting $setting"; exit 1 ;;
esac
mkdir -p logs
for d in diabetes130 wids2020; do
  for s in 0 1 2; do
    tag=v4${setting}_s$s
    if ! $PY scripts/run_experiment.py --dataset $d --seed $s --tag $tag "${COMMON[@]}" ${EXTRA[@]+"${EXTRA[@]}"} \
         > logs/${d}_$tag.out 2> logs/${d}_$tag.err; then
      echo "FAILED $d $tag"
    fi
  done
  $PY scripts/analyze.py --out results/${d}_v4$setting results/${d}_v4${setting}_s{0,1,2}
done
echo "finished $setting"
