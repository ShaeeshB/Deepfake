#!/bin/bash
# Stage 12 (after stage 11): the face-manipulation check inside the deployed system. Face crops + features for the system's held-out
# real clips, then the combined evaluation (scripts/eval_face_combined.py -> runs/face_combined.json). Log: runs/logs/stage12.log
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs
{
  until grep -q STAGE11_DONE $L/stage11.log 2>/dev/null; do sleep 60; done
  $PY scripts/extract_faces.py reals && $PY scripts/eval_face_combined.py && echo STAGE12_DONE
} >> $L/stage12.log 2>&1
