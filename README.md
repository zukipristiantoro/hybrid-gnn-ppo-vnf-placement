# AI-Driven Resource Provisioning in NFV Environments

Code and data accompanying the manuscript *"AI-driven resource provisioning
in NFV environments for network infrastructure optimization"* by
Zuki Pristiantoro Putro, Achmad Udin Zailani, and Haddad Alwi Yaffie
(Telkom University, Jakarta), submitted to Jurnal RESTI.

The study formulates Virtual Network Function (VNF) placement and Service
Function Chain (SFC) embedding as a sequential decision task and solves it
with a hybrid Graph Neural Network + Proximal Policy Optimization (GNN-PPO)
agent with an attention mechanism. The agent is evaluated entirely inside a
pure-Python discrete-event simulator over four real Internet Topology Zoo
substrates (Geant2012, Cogentco, Uunet, Abilene) against First Fit Decreasing (FFD), Best Fit Decreasing (BFD), and
Random Fit heuristics and a vanilla PPO (MLP encoder) ablation, on
acceptance ratio, utilization, fragmentation, end-to-end latency, energy
consumption, and SLA violation rate. No NFV orchestrator, SDN controller,
NS-3, or OpenStack testbed is involved.

## Contents

- `code/phase1/` — simulator, topology loading, FFD baseline, Phase 1 runner
- `code/phase2/` — GNN encoder, PPO agent, environment (`env.py`), training
  and evaluation scripts, configuration (`config.yaml`)
- `data/` — Internet Topology Zoo GML files for the four substrates and the
  SNDLib matrices used only to calibrate the synthetic bandwidth-demand range
- `results/phase1/`, `results/phase2/` — evaluation outputs
  (`eval_all.csv`, `summary_final.json`, calibration and FFD summaries)
- `reports/` — Phase 1-4 experiment reports
- `code/reproduce_tables.py` — derives Tables 3-4 and Figures 4-6 data
  from the result CSVs with stream-level seed pooling
- `code/phase3/` — BFD/Random Fit baselines, per-request and load-sensitivity runs
- `code/phase4/` — attention ablation and Cogentco second-seed training/evaluation
- `results/phase3/`, `results/phase4/` — baseline, load, ablation, and pooled Cogentco outputs
- `figures/` — scripts that generate the manuscript figures

Trained checkpoints and virtual environments are not included.

## Usage

### 1. Clone and install

```bash
git clone https://github.com/zukipristiantoro/hybrid-gnn-ppo-vnf-placement.git
cd hybrid-gnn-ppo-vnf-placement
python3 -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas scipy networkx pyyaml matplotlib
```

Python 3.12 was used for the manuscript experiments. A GPU is not
required; all training and evaluation run on CPU.

### 2. Phase 1 — simulator and FFD baseline

```bash
python code/phase1/run_phase1.py
```

This loads the four Topology Zoo substrates in `data/`, generates the
synthetic Poisson request streams configured in `code/phase1/config.yaml`,
and evaluates the First Fit Decreasing (FFD) baseline. Outputs are written
under `results/phase1/`.

### 3. Calibration

```bash
python code/phase2/calibrate.py
```

Computes the per-topology arrival-rate normalisation and SLA budgets used
in Phase 2 and writes `results/phase2/calibration.json`. The calibrated
values are already recorded in `code/phase2/config.yaml`, so this step is
only needed if you change the substrate or request-stream parameters.

### 4. Train a model

Trained checkpoints are not included in this repository, so train before
evaluating a learned method:

```bash
# GNN-PPO on Geant2012, 500 episodes, seed 11
python code/phase2/train.py --topo Geant2012 --method gnn \
    --episodes 500 --seed 11 --out checkpoints/geant2012_gnn_seed11

# Vanilla PPO (MLP encoder) ablation
python code/phase2/train.py --topo Geant2012 --method mlp \
    --episodes 500 --seed 11 --out checkpoints/geant2012_mlp_seed11
```

`--topo` accepts `Geant2012`, `Cogentco`, `Uunet`, and `Abilene`.
Training is CPU-only and slow on the large Cogentco substrate (about
16 s/episode for GNN-PPO); the shell scripts `code/phase2/run_*_queue.sh`
show the exact command sequences used for the manuscript. Use
`--resume <checkpoint>` to continue an interrupted run.

### 5. Evaluate

```bash
# Learned method on the 30 evaluation streams (seeds 101-130)
python code/phase2/evaluate.py --topo Geant2012 --method gnn \
    --ckpt checkpoints/geant2012_gnn_seed11 --model-seed 11 \
    --streams 101-130 --out results/eval_geant2012_gnn.csv

# FFD heuristic (no checkpoint needed)
python code/phase2/evaluate.py --topo Geant2012 --method ffd \
    --streams 101-130 --out results/eval_geant2012_ffd.csv
```

Each run reports acceptance ratio, utilization, fragmentation, mean
end-to-end latency, energy consumption, and SLA violation rate per stream.

### 6. Summarise and plot

```bash
python code/phase2/summarize.py
python code/phase2/plot_curves.py
```

`summarize.py` aggregates the per-stream evaluation CSVs into mean ± 95%
confidence intervals with Wilcoxon signed-rank comparisons.

### 7. Phase 3/4, pooling, and reproducing Tables 3-4 / Figures 4-7

Phase 3 adds the BFD and Random Fit heuristics, per-request chain-length
records, and load-sensitivity runs (`code/phase3/`, outputs in
`results/phase3/`). Phase 4 adds the attention ablation and the second
Cogentco training seed (`code/phase4/`, outputs in `results/phase4/`).

To reproduce the manuscript Tables 3-4 exactly from the shipped result
CSVs, without retraining:

```bash
python code/reproduce_tables.py
```

This pools learned methods at stream level (average over training seeds
within each of the 30 evaluation streams, then mean ± 95% CI over
streams). Cogentco GNN-PPO pools seeds 11 and 12, giving acceptance
0.452, latency 44.35 ms, SLA violation 0.070, and energy 16,135 kW.tu.
Geant2012 uses three seeds; Uunet and Abilene use two. It writes
`results/reproduced_tables.json`.

Regenerate Figures 4-7 (pooled Cogentco; Figure 7 load scope: Cogentco
15 streams GNN-PPO/FFD only, Uunet GNN-PPO/FFD, vanilla PPO on
Geant2012/Abilene only, no BFD/Random Fit):

```bash
python figures/make_figures_4_7.py
```

`code/phase3/make_figures_phase3.py` is superseded: its summary input
reported Cogentco seed 11 only. Figures 1-3 scripts are also in
`figures/`.

### Configuration

All experiment parameters — request-stream distributions, reward weights,
PPO hyperparameters (clip epsilon, GAE lambda, learning rate, batch size),
and per-topology load/SLA calibration — are in `code/phase1/config.yaml`
and `code/phase2/config.yaml`. Edit those files to run variants; no code
changes are needed for parameter sweeps.

## Reproducing

Python 3.12 with PyTorch (CPU), NumPy, pandas, SciPy, and NetworkX.
Configuration (request-stream parameters, reward weights, PPO
hyperparameters, per-topology load and SLA calibration) is in
`code/phase1/config.yaml` and `code/phase2/config.yaml`. Models in the
manuscript were trained for 500 episodes per seed and evaluated greedily
on 30 independent request streams (seeds 101–130).

Cogentco GNN-PPO results in the manuscript pool two training seeds
(11 and 12); the attention ablation compares against the seed-11 model
on both sides. See `reports/phase4_report.md`.

## Funding

This research was supported by Direktorat PPM Universitas Telkom
under the Skema Penelitian Dosen Pemula, grant
6692/LIT06/PPM-LIT/2026.
