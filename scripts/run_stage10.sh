#!/bin/bash
# Stage 10: training seeds 1 and 2 for the stage 7-9 comparisons, which were single runs (seed 0; README §8 limitation 8).
#   <recipe>_sys          four generators held out, seeds 1,2   (seed 0: runs/system2_eval_<recipe>.json)
#   <recipe>_lsoo_<src>   leave one real source out, seeds 1,2  (seed 0: runs/system2_eval_<recipe>_lsoo_<src>.json)
# recipes: base4 (v1.0 recipe, current data), style (+ style augmentation), sr (+ style + re-encoded real copies), adv (+ PGD copies)
# Seeds != 0 export no model and write runs/system2_scores_<tag>_seed{1,2}.npz; results go to runs/system2_eval_<tag>_seeds12.json.
# Waits for the face-swap jobs (one heavy job at a time); a step whose results file already has seed 2 is skipped (rerun = resume).
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs
step() {   # step <tag> <env...>
  local tag=$1; shift; local out=runs/system2_eval_${tag}_seeds12.json
  if [ -f $out ] && grep -q '"2"' $out; then echo "$(date +%H:%M) skip $tag (done)"; return; fi
  echo "$(date +%H:%M) start $tag"
  env USE_AUG=1 USE_AUG_NOISE=1 SEEDS=1,2 TAG=_$tag OUT=$out "$@" $PY scripts/system2.py system > $L/stage10_$tag.log 2>&1
  echo "$(date +%H:%M) $tag exit $?"
}
{
  while pgrep -f "faceswap_train.py|extract_faces.py" > /dev/null; do sleep 60; done
  step base4
  step style USE_AUG_STYLE=1
  step sr    USE_AUG_STYLE=1 USE_AUG_REAL=1
  step adv   USE_AUG_ADV=1
  for src in pexels mixkit davis ssv2; do
    step base4_lsoo_$src EXCLUDE_REAL_SOURCES=$src
    step style_lsoo_$src EXCLUDE_REAL_SOURCES=$src USE_AUG_STYLE=1
    step sr_lsoo_$src    EXCLUDE_REAL_SOURCES=$src USE_AUG_STYLE=1 USE_AUG_REAL=1
  done
  echo STAGE10_DONE
} >> $L/stage10.log 2>&1
