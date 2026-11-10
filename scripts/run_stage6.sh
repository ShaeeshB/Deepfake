#!/bin/bash
# Stage 6 (after stage 5; one heavy job at a time). Logs: runs/logs/stage6_*.log; exit codes: runs/logs/stage6.log
#   vlm_qwen3   VLM evaluation with Qwen3-VL-4B (anomaly prompt and judge prompt; compare runs/vlm_eval.json, Qwen2.5-VL-3B)
#   real4       append the fourth real batch (more Mixkit and Pexels stock footage) to the manifest and every feature bank
#   prod_base   production candidate: trained on ALL generators (HOLD_OUT empty), recipe of v1.0 (base + noise augmentation)
#   prod_real   same + recompression copies of new-source real footage (USE_AUG_REAL=1)
#   probe_*     re-encoding probe on both candidates (held-out Pexels test2 clips, native vs re-encoded like GenVideo)
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs
step() { local name=$1; shift; echo "$(date +%H:%M) start $name"; env "$@" > $L/stage6_$name.log 2>&1; local rc=$?; echo "$(date +%H:%M) $name exit $rc"; }
export USE_AUG=1 USE_AUG_NOISE=1
{
  until grep -q STAGE5_DONE $L/stage5.log 2>/dev/null; do sleep 60; done
  until grep -q "^EXIT" $L/fetch_qwen3vl.log 2>/dev/null; do sleep 60; done
  step vlm_qwen3  DEEPFAKE_VLM=qwen3vl-4b $PY scripts/eval_vlm.py 30 _qwen3vl
  until grep -q "^EXIT" $L/fetch_real4.log 2>/dev/null; do sleep 60; done
  step real4_prep $PY scripts/fetch_real4.py prep
  step real4      $PY scripts/append_sources.py data/manifest/real4_rows.csv
  step prod_base  HOLD_OUT= SEEDS=0 TAG=_prod_base OUT=runs/system2_eval_prod_base.json EXPORT=models/system2_prod_base.joblib $PY scripts/system2.py system
  step prod_real  HOLD_OUT= SEEDS=0 TAG=_prod_real OUT=runs/system2_eval_prod_real.json EXPORT=models/system2_prod_real.joblib USE_AUG_REAL=1 $PY scripts/system2.py system
  step probe_base DEEPFAKE_MODEL=models/system2_prod_base.joblib $PY scripts/latte_probe.py 150 _prod_base
  step probe_real DEEPFAKE_MODEL=models/system2_prod_real.joblib $PY scripts/latte_probe.py 150 _prod_real
  echo STAGE6_DONE
} >> $L/stage6.log 2>&1
