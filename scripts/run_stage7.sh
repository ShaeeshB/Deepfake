#!/bin/bash
# Stage 7 (work on the limitations without new downloads; one heavy job at a time). Logs: runs/logs/stage7_*.log; runs/logs/stage7.log
#   reports5     structured report claims on a fourth held-out sample (started separately; waited for here)
#   aug_style    "style" augmentation: colour grading / sharpening / vignette + H.264 CRF 18-45 on a new 1/6 of the training rows
#   style_sys    v1.0 recipe + style augmentation, four generators held out, seed 0   (compare runs/system2_eval_final.json seed 0)
#   style_lsoo_* the same, leaving one real source out of training (compare runs/system2_eval_lsoo_<source>.json)
#   style_probe  re-encoding probe (held-out Pexels native vs re-encoded like GenVideo; compare runs/latte_probe.json)
#   style_robust robustness on the same 160 fakes + 160 reals, v1.0 and style model paired (compare runs/robustness4.json)
# Models are exported to $S, never to models/: models/system2.joblib stays the evaluated v1.0.
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs; S=${S:-runs/stage7_models}; mkdir -p $S
step() { local name=$1; shift; echo "$(date +%H:%M) start $name"; env "$@" > $L/stage7_$name.log 2>&1; local rc=$?; echo "$(date +%H:%M) $name exit $rc"; }
export USE_AUG=1 USE_AUG_NOISE=1
{
  while pgrep -f "eval_reports2.py 30 41" > /dev/null; do sleep 30; done
  step aug_style   $PY scripts/extract_augml.py style
  step style_sys   USE_AUG_STYLE=1 SEEDS=0 TAG=_style OUT=runs/system2_eval_style.json EXPORT=$S/style.joblib $PY scripts/system2.py system
  for src in pexels mixkit davis ssv2; do
    step style_lsoo_$src USE_AUG_STYLE=1 EXCLUDE_REAL_SOURCES=$src SEEDS=0 TAG=_style_lsoo_$src OUT=runs/system2_eval_style_lsoo_$src.json EXPORT=$S/style_lsoo_$src.joblib $PY scripts/system2.py system
  done
  step style_probe  DEEPFAKE_MODEL=$S/style.joblib $PY scripts/latte_probe.py 150 _style
  step style_robust MODELS=final=models/system2.joblib,style=$S/style.joblib $PY scripts/robustness2.py 40 160 runs/robustness_style.json
  echo STAGE7_DONE
} >> $L/stage7.log 2>&1
