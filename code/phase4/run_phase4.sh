#!/bin/bash
# Phase 4 queue: ablation (Geant, Uunet, Abilene), Cogentco seed12, Cogentco ablation.
# Resumable: skips training if ckpt_ep500 exists, resumes from latest ckpt otherwise;
# skips evaluation if result CSV already has 30 rows.
set -u
cd "$(dirname "$0")/../.."   # experiments/
PY=phase2/venv/bin/python

run_job() {
  local topo=$1 seed=$2 noatt=$3 label=$4 name=$5
  local out=phase4/checkpoints/$name
  local csv=phase4/results/eval_${name}.csv
  if [ ! -f "$out/ckpt_ep500.pt" ]; then
    local resume=""
    local latest=$(ls "$out"/ckpt_ep*.pt 2>/dev/null | sort -t p -k3 -n | tail -1)
    # numeric sort by episode
    latest=$(ls "$out"/ckpt_ep*.pt 2>/dev/null | sed 's/.*ckpt_ep\([0-9]*\)\.pt/\1 &/' | sort -n | tail -1 | cut -d' ' -f2)
    if [ -n "$latest" ]; then resume="--resume $latest"; echo "RESUME $name from $latest"; fi
    echo "TRAIN $name $(date)"
    $PY phase4/code/train.py --topo "$topo" --method gnn --episodes 500 \
        --seed "$seed" --out "$out" $noatt $resume || return 1
  fi
  local rows=0
  [ -f "$csv" ] && rows=$(($(wc -l < "$csv") - 1))
  if [ "$rows" -lt 30 ]; then
    rm -f "$csv"
    echo "EVAL $name $(date)"
    $PY phase4/code/evaluate.py --topo "$topo" --method gnn \
        --ckpt "$out/ckpt_ep500.pt" --model-seed "$seed" \
        --streams 101-130 --out "$csv" $noatt --label "$label" || return 1
  fi
  echo "DONE-JOB $name $(date)"
}

run_job Geant2012 11 --no-attention gnn_noatt geant_noatt_s11
run_job Uunet     11 --no-attention gnn_noatt uunet_noatt_s11
run_job Abilene   11 --no-attention gnn_noatt abilene_noatt_s11
run_job Cogentco  12 ""             gnn       cogentco_gnn_s12
run_job Cogentco  11 --no-attention gnn_noatt cogentco_noatt_s11
echo "ALL PHASE4 JOBS DONE $(date)"
