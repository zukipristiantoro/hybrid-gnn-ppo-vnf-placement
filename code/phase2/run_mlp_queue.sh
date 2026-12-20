#!/bin/bash
# Main-run MLP queue (sequential). See run_gnn_queue.sh for the
# checkpoint/resume convention.
cd ~/workspace/goals/beei-paper-q3-check/experiments/phase2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=./venv/bin/python
run() { echo "=== $(date +%H:%M:%S) START $* ==="; "$@"; echo "=== $(date +%H:%M:%S) DONE rc=$? ==="; }

run $PY code/train.py --topo Cogentco --method mlp --episodes 500 --seed 11 --out checkpoints/main/cogentco_mlp_s11
run $PY code/train.py --topo Cogentco --method mlp --episodes 500 --seed 12 --out checkpoints/main/cogentco_mlp_s12
run $PY code/train.py --topo Geant2012 --method mlp --episodes 500 --seed 13 --out checkpoints/main/geant_mlp_s13
run $PY code/train.py --topo Uunet --method mlp --episodes 500 --seed 11 --out checkpoints/main/uunet_mlp_s11
run $PY code/train.py --topo Uunet --method mlp --episodes 500 --seed 12 --out checkpoints/main/uunet_mlp_s12
run $PY code/train.py --topo Abilene --method mlp --episodes 500 --seed 11 --out checkpoints/main/abilene_mlp_s11
run $PY code/train.py --topo Abilene --method mlp --episodes 500 --seed 12 --out checkpoints/main/abilene_mlp_s12
echo "=== $(date +%H:%M:%S) MLP QUEUE COMPLETE ==="
