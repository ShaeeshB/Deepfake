#!/bin/bash
# Stage 3: every evaluation of the final deployed model that needs the GPU, strictly one at a time (run after run_stage2.sh).
# A failing step is logged and the next one still runs. Logs: runs/logs/stage3_*.log; exit codes: runs/logs/stage3.log
cd "$(dirname "$0")/.."; PY=".venv/bin/python -W ignore"; L=runs/logs
step() { local name=$1; shift; echo "$(date +%H:%M) start $name"; env "$@" > $L/stage3_$name.log 2>&1; local rc=$?; echo "$(date +%H:%M) $name exit $rc"; }
step robustness  MODELS=final=models/system2.joblib,v1=models/system2_v1.joblib $PY scripts/robustness2.py 40 160 runs/robustness4.json
step adversarial $PY scripts/adversarial.py 10
step ablation_full $PY scripts/run_ablation2.py 0 0 best_single,tools_only,tools_only_2win,+rag,scripted_agent _final_full
step ablation_llm  $PY scripts/run_ablation2.py 25 100 tools_only_2win,scripted_agent,full_agent _final_llm
step reports2    $PY scripts/eval_reports2.py 30
step reports3    $PY scripts/eval_reports2.py 30 21 runs/reports3
step vlm         $PY scripts/eval_vlm.py 30
step faceswap    $PY scripts/faceswap_check.py
step latte       $PY scripts/latte_probe.py 150
step finetune    $PY scripts/finetune_clip.py 2
echo STAGE3_DONE
