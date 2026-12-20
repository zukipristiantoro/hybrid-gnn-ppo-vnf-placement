#!/bin/bash
# Resume the tail of the GNN queue (queue2 was killed at Uunet s12 ep 465).
cd ~/workspace/goals/beei-paper-q3-check/experiments/phase2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=./venv/bin/python
run() { echo "=== $(date +%H:%M:%S) START $* ==="; "$@"; echo "=== $(date +%H:%M:%S) DONE rc=$? ==="; }

run $PY code/train.py --topo Uunet --method gnn --episodes 500 --seed 12 --out checkpoints/main/uunet_gnn_s12 --resume checkpoints/main/uunet_gnn_s12/ckpt_ep450.pt
run $PY code/train.py --topo Abilene --method gnn --episodes 500 --seed 11 --out checkpoints/main/abilene_gnn_s11
run $PY code/train.py --topo Abilene --method gnn --episodes 500 --seed 12 --out checkpoints/main/abilene_gnn_s12
echo "=== $(date +%H:%M:%S) GNN QUEUE 3 COMPLETE ==="
ls checkpoints/main/*/ckpt_ep500.pt
