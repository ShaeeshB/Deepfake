#!/bin/bash
# Stage 8 (after stage 7; one heavy job at a time). Logs: runs/logs/stage8_*.log; runs/logs/stage8.log
#   base4_*      baseline for stage 7: the v1.0 recipe WITHOUT style augmentation on the current data (which includes the fourth real
#                batch added after v1.0), split + LSOO for the same four sources, so the style comparison changes one thing only
#   framing      framing probe on the v1.0 model (vertical, letterbox, pillarbox, blurred-background vertical, 144p, 96p)
#   adv_aug      PGD adversarial training copies of 200 fake + 200 real training clips, against the v1.0 model
#   adv_sys      v1.0 recipe + adversarial copies, four generators held out, seed 0 (clean accuracy cost)
#   adv_attack   white-box PGD against the adversarially trained model (same 60 clips as runs/adversarial.json)
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs; S=${S:-runs/stage7_models}; mkdir -p $S
step() { local name=$1; shift; echo "$(date +%H:%M) start $name"; env "$@" > $L/stage8_$name.log 2>&1; local rc=$?; echo "$(date +%H:%M) $name exit $rc"; }
export USE_AUG=1 USE_AUG_NOISE=1
{
  until grep -q STAGE7_DONE $L/stage7.log 2>/dev/null; do sleep 60; done
  step base4_sys  SEEDS=0 TAG=_base4 OUT=runs/system2_eval_base4.json EXPORT=$S/base4.joblib $PY scripts/system2.py system
  for src in pexels mixkit davis ssv2; do
    step base4_lsoo_$src EXCLUDE_REAL_SOURCES=$src SEEDS=0 TAG=_base4_lsoo_$src OUT=runs/system2_eval_base4_lsoo_$src.json EXPORT=$S/base4_lsoo_$src.joblib $PY scripts/system2.py system
  done
  step framing    $PY scripts/framing_probe.py 120
  step adv_aug    $PY scripts/adv_augment.py 200
  step adv_sys    USE_AUG_ADV=1 SEEDS=0 TAG=_adv OUT=runs/system2_eval_adv.json EXPORT=$S/adv.joblib $PY scripts/system2.py system
  step adv_attack DEEPFAKE_MODEL=$S/adv.joblib $PY scripts/adversarial.py 10 _advtrained
  echo STAGE8_DONE
} >> $L/stage8.log 2>&1
