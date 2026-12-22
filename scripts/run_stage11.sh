#!/bin/bash
# Stage 11: FaceForensics++ originals (YouTube news-style footage) as a ninth real source. Logs: runs/logs/stage11_*.log, stage11.log
#   append       data/manifest/ffpp_rows.csv -> manifest + every feature bank (the manifest is backed up first)
#   ffpp_sys     v1.0 recipe on the new data, four generators held out, seeds 0-2  (compare base4, runs/system2_eval_base4*.json)
#   ffpp_lsoo    the same without FF++ in training, seeds 0-2: FF++ false-positive rate when the source is unseen (paired control)
# Models are exported to $S, never to models/.
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs; S=runs/stage7_models
step() { local name=$1; shift; echo "$(date +%H:%M) start $name"; env "$@" > $L/stage11_$name.log 2>&1; local rc=$?; echo "$(date +%H:%M) $name exit $rc"; return $rc; }
export USE_AUG=1 USE_AUG_NOISE=1
{
  [ -f data/manifest/synthetic.before_ffpp.csv ] || cp data/manifest/synthetic.csv data/manifest/synthetic.before_ffpp.csv
  step prep   $PY scripts/prep_ffpp_real.py || exit 1
  step append $PY scripts/append_sources.py data/manifest/ffpp_rows.csv || exit 1
  step ffpp_sys  SEEDS=0,1,2 TAG=_ffpp OUT=runs/system2_eval_ffpp.json EXPORT=$S/ffpp.joblib $PY scripts/system2.py system
  step ffpp_lsoo EXCLUDE_REAL_SOURCES=ffpp SEEDS=0,1,2 TAG=_ffpp_lsoo OUT=runs/system2_eval_ffpp_lsoo.json EXPORT=$S/ffpp_lsoo.joblib $PY scripts/system2.py system
  echo STAGE11_DONE
} >> $L/stage11.log 2>&1
