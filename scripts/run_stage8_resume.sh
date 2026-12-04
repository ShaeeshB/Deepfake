#!/bin/bash
# Restart stage 8 if the frozen chain was lost (e.g. reboot) after 13 November 00:40.
# Done before the pause: base4 split + 4 LSOO, framing, adv_aug, adv_sys (runs/stage7_models/adv.joblib).
# Only adv_attack was unfinished (it writes runs/adversarial_advtrained.json at the end; partial log saved as
# runs/logs/stage8_adv_attack.partial-*.log). Stage 9 still waits on STAGE8_DONE: start run_stage9.sh as well.
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs; S=${S:-runs/stage7_models}
export USE_AUG=1 USE_AUG_NOISE=1
{
  echo "$(date +%H:%M) restart adv_attack"
  DEEPFAKE_MODEL=$S/adv.joblib $PY scripts/adversarial.py 10 _advtrained > $L/stage8_adv_attack.log 2>&1
  echo "$(date +%H:%M) adv_attack exit $?"
  echo STAGE8_DONE
} >> $L/stage8.log 2>&1
