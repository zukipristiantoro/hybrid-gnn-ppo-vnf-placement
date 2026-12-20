#!/bin/bash
# Finisher GNN queue: resume Cogentco s11 from ckpt_ep150, then jobs 2-6.
# Job 7 (Cogentco GNN s12) is a stretch goal, run only if time permits.
cd ~/workspace/goals/beei-paper-q3-check/experiments/phase2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=./venv/bin/python
run() { echo "=== $(date +%H:%M:%S) START $* ==="; "$@"; echo "=== $(date +%H:%M:%S) DONE rc=$? ==="; }

run $PY code/train.py --topo Cogentco --method gnn --episodes 500 --seed 11 --out checkpoints/main/cogentco_gnn_s11 --resume checkpoints/main/cogentco_gnn_s11/ckpt_ep150.pt
run $PY code/train.py --topo Geant2012 --method gnn --episodes 500 --seed 13 --out checkpoints/main/geant_gnn_s13
run $PY code/train.py --topo Uunet --method gnn --episodes 500 --seed 11 --out checkpoints/main/uunet_gnn_s11
run $PY code/train.py --topo Uunet --method gnn --episodes 500 --seed 12 --out checkpoints/main/uunet_gnn_s12
run $PY code/train.py --topo Abilene --method gnn --episodes 500 --seed 11 --out checkpoints/main/abilene_gnn_s11
run $PY code/train.py --topo Abilene --method gnn --episodes 500 --seed 12 --out checkpoints/main/abilene_gnn_s12
echo "=== $(date +%H:%M:%S) GNN QUEUE 2 COMPLETE (jobs 1-6) ==="
