#!/bin/bash
# Resume stage 7 after the 16:44 thermal shutdown on 12 November: only style_robust was unfinished (3 of 12 perturbations saved).
# RESUME=1 skips the saved perturbations; the log is appended to, not replaced. Stages 8 and 9 wait on STAGE7_DONE / STAGE8_DONE.
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs; S=${S:-runs/stage7_models}
export USE_AUG=1 USE_AUG_NOISE=1
{
  echo "$(date +%H:%M) resume style_robust"
  echo "--- resumed $(date '+%F %H:%M')" >> $L/stage7_style_robust.log
  RESUME=1 MODELS=final=models/system2.joblib,style=$S/style.joblib $PY scripts/robustness2.py 40 160 runs/robustness_style.json >> $L/stage7_style_robust.log 2>&1
  echo "$(date +%H:%M) style_robust exit $?"
  echo STAGE7_DONE
} >> $L/stage7.log 2>&1
