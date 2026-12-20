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
substrates (Geant2012, Cogentco, Uunet, Abilene) against a First Fit
Decreasing (FFD) heuristic and a vanilla PPO (MLP encoder) ablation, on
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
- `reports/` — Phase 1 and Phase 2 experiment reports
- `figures/` — scripts that generate the manuscript figures

Trained checkpoints and virtual environments are not included.

## Reproducing

Python 3.12 with PyTorch (CPU), NumPy, pandas, SciPy, and NetworkX.
Configuration (request-stream parameters, reward weights, PPO
hyperparameters, per-topology load and SLA calibration) is in
`code/phase1/config.yaml` and `code/phase2/config.yaml`. Models in the
manuscript were trained for 500 episodes per seed and evaluated greedily
on 30 independent request streams (seeds 101–130).

## Funding

This research was supported by an internal research grant from
Telkom University, Jakarta.
