#!/bin/bash
# Stage 2: final model (3 seeds, deployed), leave-one-generator-out with 3 seeds, leave-one-real-source-out for every real source.
# FINAL_ENV holds the configuration chosen in stage 1, e.g. FINAL_ENV="USE_W4=1". Heavy jobs strictly one at a time.
set -e; cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs; S=${TMPDIR:-/tmp}/deepfake_stage; mkdir -p $S
export USE_AUG=1 USE_AUG_NOISE=1; [ -n "$FINAL_ENV" ] && export $FINAL_ENV
[ -f models/system2_v1.joblib ] || cp models/system2.joblib models/system2_v1.joblib          # the 9 November model, kept for comparison
TAG=_final OUT=runs/system2_eval_final.json $PY scripts/system2.py system > $L/stage2_final.log 2>&1
cp models/system2.joblib models/system2_final.joblib
for s in 0 1 2; do LOGO_SEED=$s TAG=_final $PY scripts/system2.py logo > $L/stage2_logo_seed$s.log 2>&1; cp runs/logo2_results_final.json runs/logo2_results_final_seed$s.json; done
for src in pexels hmdb51 ssv2 epic charades mixkit dashcam davis; do
  EXCLUDE_REAL_SOURCES=$src SEEDS=0 TAG=_lsoo_$src OUT=runs/system2_eval_lsoo_$src.json EXPORT=$S/lsoo_$src.joblib $PY scripts/system2.py system > $L/stage2_lsoo_$src.log 2>&1
done
$PY scripts/logo_ci.py _final > $L/stage2_logo_ci.log 2>&1
$PY scripts/eval_calibration.py > $L/stage2_calibration.log 2>&1
$PY scripts/eval_retrieval_inuse.py runs/system2_scores_final_seed0.npz > $L/stage2_retrieval.log 2>&1
echo STAGE2_DONE
