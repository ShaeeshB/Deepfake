#!/bin/bash
# Stage 4 (limitations work after v1.0): one heavy job at a time. Logs: runs/logs/stage4_*.log; exit codes: runs/logs/stage4.log
#   scan        whole-video scan vs the first-window verdict, with spliced clips            (scripts/eval_scan.py)
#   s1_real     single-seed system split with recompression copies of the new-source reals  (USE_AUG_REAL=1; compare runs/system2_eval_s1_base.json)
#   probe_real  re-encoding probe on that model (does re-encoding still move real-footage scores?)
#   reports4    a third, fresh report sample for a held-out test of the revised guardrail
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs
step() { local name=$1; shift; echo "$(date +%H:%M) start $name"; env "$@" > $L/stage4_$name.log 2>&1; local rc=$?; echo "$(date +%H:%M) $name exit $rc"; }
export USE_AUG=1 USE_AUG_NOISE=1
{
  while [ -f runs/logs/eval_scan.log ] && ! grep -q "^EXIT" runs/logs/eval_scan.log; do sleep 60; done     # scan was started separately
  echo "$(date +%H:%M) scan $(grep '^EXIT' runs/logs/eval_scan.log)"
  step s1_real    SEEDS=0 TAG=_s1_real OUT=runs/system2_eval_s1_real.json EXPORT=models/system2_s1_real.joblib USE_AUG_REAL=1 $PY scripts/system2.py system
  step probe_real DEEPFAKE_MODEL=models/system2_s1_real.joblib $PY scripts/latte_probe.py 150 _s1_real
  step reports4   $PY scripts/eval_reports2.py 30 31 runs/reports4
  echo STAGE4_DONE
} >> $L/stage4.log 2>&1
