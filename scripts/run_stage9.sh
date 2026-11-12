#!/bin/bash
# Stage 9 (after stage 8; one heavy job at a time). Logs: runs/logs/stage9_*.log; runs/logs/stage9.log
#   sr_*   style augmentation + re-encoded real-footage copies together (USE_AUG_STYLE=1 USE_AUG_REAL=1), four generators held out:
#          split, LSOO for the four sources with the most false alarms, and the re-encoding probe (compare stage 7 and base4)
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs; S=${S:-runs/stage7_models}; mkdir -p $S
step() { local name=$1; shift; echo "$(date +%H:%M) start $name"; env "$@" > $L/stage9_$name.log 2>&1; local rc=$?; echo "$(date +%H:%M) $name exit $rc"; }
export USE_AUG=1 USE_AUG_NOISE=1 USE_AUG_STYLE=1 USE_AUG_REAL=1
{
  until grep -q STAGE8_DONE $L/stage8.log 2>/dev/null; do sleep 60; done
  step sr_sys SEEDS=0 TAG=_sr OUT=runs/system2_eval_sr.json EXPORT=$S/sr.joblib $PY scripts/system2.py system
  for src in pexels mixkit davis ssv2; do
    step sr_lsoo_$src EXCLUDE_REAL_SOURCES=$src SEEDS=0 TAG=_sr_lsoo_$src OUT=runs/system2_eval_sr_lsoo_$src.json EXPORT=$S/sr_lsoo_$src.joblib $PY scripts/system2.py system
  done
  step sr_probe DEEPFAKE_MODEL=$S/sr.joblib $PY scripts/latte_probe.py 150 _sr
  echo STAGE9_DONE
} >> $L/stage9.log 2>&1
