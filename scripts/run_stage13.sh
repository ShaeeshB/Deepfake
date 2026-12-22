#!/bin/bash
# Stage 13: the face check trained with everyday real faces (README §6.13). Face crops of the system's train + val real clips
# (extract_faces.py reals is resumable: the test clips are already done), the aug+sbi0+reals face model (threshold chosen on the
# validation real clips), then the combined false-positive / recall table for it.
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs
{
  echo "$(date +%H:%M) start extract reals";  $PY scripts/extract_faces.py reals > $L/stage13_extract.log 2>&1;  echo "$(date +%H:%M) extract exit $?"
  echo "$(date +%H:%M) start train";  $PY scripts/faceswap_train.py ml aug+sbi0+reals > "$L/faceswap_train_ml_aug+sbi0+reals.log" 2>&1;  echo "$(date +%H:%M) train exit $?"
  DEEPFAKE_FACE_MODEL="models/faceswap_probe_aug+sbi0+reals.joblib" OUT=runs/face_combined_reals.json $PY scripts/eval_face_combined.py > $L/stage13_eval.log 2>&1
  echo "$(date +%H:%M) eval exit $?"; echo STAGE13_DONE
} >> $L/stage13.log 2>&1
