#!/bin/bash
# Main-run GNN queue (sequential). Run in background; each job saves
# checkpoints every 50 episodes, so an interruption loses at most 50
# episodes and the job can be resumed with --resume <ckpt>.
# Order: slowest / most valuable first. Job 7 (Cogentco seed 12) is a
# stretch goal: run it only if time permits after jobs 1-6.
cd ~/workspace/goals/beei-paper-q3-check/experiments/phase2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=./venv/bin/python
run() { echo "=== $(date +%H:%M:%S) START $* ==="; "$@"; echo "=== $(date +%H:%M:%S) DONE rc=$? ==="; }

run $PY code/train.py --topo Cogentco --method gnn --episodes 500 --seed 11 --out checkpoints/main/cogentco_gnn_s11
run $PY code/train.py --topo Geant2012 --method gnn --episodes 500 --seed 13 --out checkpoints/main/geant_gnn_s13
run $PY code/train.py --topo Uunet --method gnn --episodes 500 --seed 11 --out checkpoints/main/uunet_gnn_s11
run $PY code/train.py --topo Uunet --method gnn --episodes 500 --seed 12 --out checkpoints/main/uunet_gnn_s12
run $PY code/train.py --topo Abilene --method gnn --episodes 500 --seed 11 --out checkpoints/main/abilene_gnn_s11
run $PY code/train.py --topo Abilene --method gnn --episodes 500 --seed 12 --out checkpoints/main/abilene_gnn_s12
run $PY code/train.py --topo Cogentco --method gnn --episodes 500 --seed 12 --out checkpoints/main/cogentco_gnn_s12
echo "=== $(date +%H:%M:%S) GNN QUEUE COMPLETE ==="
