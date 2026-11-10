#!/bin/bash
# Stage 1 of the final retraining (run after scripts/fetch_real3.py, the GenVidBench downloads and the w4 extraction finish).
# Heavy jobs run one at a time (training peaks at ~9-11 GB of the 15 GB RAM). Logs: runs/logs/stage1_*.log
set -e; cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs; S=${TMPDIR:-/tmp}/deepfake_stage; mkdir -p $S
export USE_AUG=1 USE_AUG_NOISE=1
$PY scripts/prep_real3.py > $L/stage1_prep_real3.log 2>&1
$PY scripts/prep_genvidbench.py > $L/stage1_prep_gvb.log 2>&1
$PY scripts/append_sources.py data/manifest/real3_rows.csv > $L/stage1_append_real3.log 2>&1
$PY scripts/append_sources.py data/manifest/genvidbench_rows.csv > $L/stage1_append_gvb.log 2>&1
$PY scripts/shortcut_checks.py > $L/stage1_shortcuts.log 2>&1
# single-seed decision runs on the final data (none overwrites the deployed model)
SEEDS=0 TAG=_s1_base OUT=runs/system2_eval_s1_base.json EXPORT=$S/s1_base.joblib $PY scripts/system2.py system > $L/stage1_base.log 2>&1
SEEDS=0 TAG=_s1_w4 OUT=runs/system2_eval_s1_w4.json EXPORT=$S/s1_w4.joblib USE_W4=1 $PY scripts/system2.py system > $L/stage1_w4.log 2>&1
SEEDS=0 TAG=_s1_noms OUT=runs/system2_eval_s1_noms.json EXPORT=$S/s1_noms.joblib EXCLUDE_GENERATORS=ModelScope $PY scripts/system2.py system > $L/stage1_noms.log 2>&1
echo STAGE1_DONE
