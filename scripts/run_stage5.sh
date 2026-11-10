#!/bin/bash
# Stage 5: purification defence evaluation (after stage 4; one heavy job at a time). Exit codes: runs/logs/stage5.log
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs
step() { local name=$1; shift; echo "$(date +%H:%M) start $name"; env "$@" > $L/stage5_$name.log 2>&1; local rc=$?; echo "$(date +%H:%M) $name exit $rc"; }
{
  until grep -q STAGE4_DONE runs/logs/stage4.log 2>/dev/null; do sleep 60; done
  step defense $PY scripts/adversarial_defense.py 5 300
  echo STAGE5_DONE
} >> $L/stage5.log 2>&1
