#!/bin/bash
# Face-manipulation probe, full rerun (README §6.13): face crops + CLIP features for every set, then all training recipes.
# Extraction is resumable (existing .npz are skipped). Waits for stage 10 (one heavy job at a time). Log: runs/logs/faceswap.log
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs
{
  until grep -q STAGE10_DONE $L/stage10.log 2>/dev/null; do sleep 60; done
  for ds in ffpp df ffpp_aug ffpp_sbi ffpp_sbi_clean ffpp_testaug; do
    if [ $ds = df ] && [ ! -d "${DF_ROOT:-/run/media/nigesh/New Volume/DeeperForensics-1.0}" ] && [ -d data/processed/faceswap/df ]; then
      echo "skip df: the DeeperForensics drive is not mounted; using the features already extracted"; continue; fi
    $PY scripts/extract_faces.py $ds || exit 1
  done
  for r in clean aug sbi aug+sbi sbi0 aug+sbi0; do echo "$(date +%H:%M) train $r"; $PY scripts/faceswap_train.py ml $r > $L/faceswap_train_ml_$r.log 2>&1; done
  echo FACESWAP_DONE
} >> $L/faceswap.log 2>&1
