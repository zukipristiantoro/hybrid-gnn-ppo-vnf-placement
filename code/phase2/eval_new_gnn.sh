#!/bin/bash
# Evaluate the newly trained main-run GNN models (30 streams 101-130,
# greedy) and append rows to results/eval_all.csv. Run AFTER the GNN
# queue finishes. Models already evaluated (pilot Geant GNN s11/s12,
# all MLP, all FFD) are NOT re-evaluated, to avoid duplicate rows.
cd ~/workspace/goals/beei-paper-q3-check/experiments/phase2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=./venv/bin/python
run() { echo "=== $(date +%H:%M:%S) START $* ==="; "$@"; echo "=== $(date +%H:%M:%S) DONE rc=$? ==="; }

run $PY code/evaluate.py --topo Cogentco --method gnn --ckpt checkpoints/main/cogentco_gnn_s11/ckpt_ep500.pt --model-seed 11 --streams 101-130 --out results/eval_all.csv
run $PY code/evaluate.py --topo Geant2012 --method gnn --ckpt checkpoints/main/geant_gnn_s13/ckpt_ep500.pt --model-seed 13 --streams 101-130 --out results/eval_all.csv
run $PY code/evaluate.py --topo Uunet --method gnn --ckpt checkpoints/main/uunet_gnn_s11/ckpt_ep500.pt --model-seed 11 --streams 101-130 --out results/eval_all.csv
run $PY code/evaluate.py --topo Uunet --method gnn --ckpt checkpoints/main/uunet_gnn_s12/ckpt_ep500.pt --model-seed 12 --streams 101-130 --out results/eval_all.csv
run $PY code/evaluate.py --topo Abilene --method gnn --ckpt checkpoints/main/abilene_gnn_s11/ckpt_ep500.pt --model-seed 11 --streams 101-130 --out results/eval_all.csv
run $PY code/evaluate.py --topo Abilene --method gnn --ckpt checkpoints/main/abilene_gnn_s12/ckpt_ep500.pt --model-seed 12 --streams 101-130 --out results/eval_all.csv
echo "=== EVAL NEW GNN COMPLETE ==="
