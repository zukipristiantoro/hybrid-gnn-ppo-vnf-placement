# Phase 4 — Attention ablation + Cogentco second seed

Protocol identical to Phase 2/3: 500 training episodes, greedy
evaluation on 30 streams (seeds 101–130), same six metrics,
mean ± 95% CI over 30 stream-level values, Wilcoxon signed-rank
paired by stream (α = 0.05). Phase 1/2/3 files were not modified;
the Google Doc was not edited. Code in `code/` (copies of Phase 2
`gnn.py`/`train.py`/`evaluate.py` with a `--no-attention` flag:
uniform neighbour weights 1/degree in every GAT layer, architecture
otherwise unchanged), checkpoints in `checkpoints/`, per-stream
results in `results/eval_*.csv`, summary in
`results/summary_phase4.json`. Checkpoints loaded with
`weights_only=True`; training checkpointed every 50 episodes and
resumed after interruptions (Uunet ablation from ep200, Cogentco
seed 12 from ep450, Cogentco ablation from ep450).

## 1. Attention ablation (seed 11) vs GNN-PPO seed 11

Acceptance / latency (ms) / SLA violation / energy (kW·tu),
mean ± 95% CI, n = 30:

| Topology | Method | Acceptance | Latency | SLA viol. | Energy |
|---|---|---:|---:|---:|---:|
| Geant2012 | no-attention | 0.756 ± 0.008 | 16.30 ± 0.20 | 0.043 ± 0.005 | 3,975 ± 76 |
| | GNN-PPO s11 | 0.764 ± 0.009 | 15.33 ± 0.18 | 0.032 ± 0.004 | 4,063 ± 80 |
| Uunet | no-attention | 0.974 ± 0.004 | 18.92 ± 0.14 | 0.030 ± 0.003 | 5,888 ± 66 |
| | GNN-PPO s11 | 0.975 ± 0.004 | 18.88 ± 0.18 | 0.028 ± 0.003 | 5,944 ± 72 |
| Abilene | no-attention | 0.967 ± 0.013 | 21.07 ± 0.38 | 0.120 ± 0.010 | 1,335 ± 49 |
| | GNN-PPO s11 | 0.965 ± 0.011 | 19.67 ± 0.42 | 0.102 ± 0.010 | 1,352 ± 49 |
| Cogentco | no-attention | 0.533 ± 0.005 | 36.68 ± 0.28 | 0.037 ± 0.002 | 16,277 ± 159 |
| | GNN-PPO s11 | 0.375 ± 0.004 | 51.64 ± 0.29 | 0.100 ± 0.004 | 14,892 ± 116 |

Wilcoxon (no-attention vs GNN-PPO s11, paired streams):
Geant2012 acceptance p = 2.1e-5, latency p = 1.9e-9, SLA p = 1.0e-6
(all favour attention); Abilene latency p = 3.2e-7, SLA p = 2.1e-4
(favour attention), acceptance p = 0.32 (n.s.); Uunet acceptance
p = 0.77, latency p = 0.84, SLA p = 0.37 (all n.s. — attention
neutral where acceptance is already near ceiling); Cogentco all
metrics p = 1.9e-9 favouring no-attention — but see §2: this is
confounded by training-seed variance, not evidence against
attention. Utilisation/fragmentation values are in
`summary_phase4.json`.

**Interpretation.** Attention helps measurably where the substrate
is contended but learnable (Geant2012, Abilene): mainly latency and
SLA, with a small acceptance gain on Geant2012, at slightly higher
energy. It is neutral on Uunet. The Cogentco comparison cannot be
read as an attention effect (next section).

## 2. Cogentco GNN-PPO seed 12 vs seed 11 — large inter-seed variance

| Metric | Seed 11 | Seed 12 | Wilcoxon p |
|---|---:|---:|---:|
| Acceptance | 0.375 ± 0.004 | 0.528 ± 0.004 | 1.9e-9 |
| Utilisation | 0.121 ± 0.001 | 0.177 ± 0.002 | 1.9e-9 |
| Fragmentation | 0.00004 | 0.0008 | 1.9e-9 |
| Latency (ms) | 51.64 ± 0.29 | 37.07 ± 0.27 | 1.9e-9 |
| Energy (kW·tu) | 14,892 ± 116 | 17,378 ± 138 | 1.9e-9 |
| SLA violation | 0.100 ± 0.004 | 0.040 ± 0.002 | 1.9e-9 |

Seed 11 was a poor training outcome on Cogentco: seed 12 accepts
41% more requests with 28% lower latency and 60% lower SLA
violation, at 17% more energy. The no-attention Cogentco model
(0.533 acceptance) lands essentially at seed-12 level, confirming
the §1 Cogentco gap is seed variance, not attention harm. Pooled
over the two GNN-PPO seeds (stream-level mean of seeds, Phase 2
convention): acceptance 0.452, latency 44.35 ms, SLA violation
0.070, energy 16,135 kW·tu — still the best acceptance/latency/SLA
of any method on Cogentco, and still the most energy-hungry.

**Consequence for the paper.** Cogentco numbers currently reported
from seed 11 alone understate GNN-PPO and overstate its SLA
violation; Tables 3/Figure 4–7 Cogentco GNN-PPO values should be
updated to the two-seed pooled values if seed 12 is adopted, and
the "single Cogentco seed" limitation can be removed. Inter-seed
variance on the largest topology is itself a finding worth one
sentence: 500-episode training is not seed-stable on Cogentco.

## 3. Scope limits

- Ablation and seed-12 are single training seeds each; on Cogentco
  that is demonstrably not enough to separate method effects from
  seed effects. A Cogentco no-attention seed 12 (and ideally a
  GNN-PPO seed 13) would be needed for a clean Cogentco ablation
  claim; each is ~1.5–2 h CPU.
- Attention ablation removes learned neighbour weighting only;
  edge features then have no pathway into the encoder, so the
  ablation also removes edge-feature use.
- All other Phase 2 limits stand (500 episodes, simulator only,
  synthetic streams, literature DRL baselines not run).

## 4. Cogentco load sensitivity, seed 12 + pooled Figure 7

Seed-12 Cogentco GNN-PPO evaluated at load scales 0.5/1.5/2.0,
streams 101–115 (matching Phase 3 Cogentco load scope); scale 1.0
reused from Phase 4 eval subset streams 101–115. Pooled with seed 11
stream-level (mean of two seeds per stream, n = 15 streams).
Data: `results/load_cogentco_gnn_s12_{0.5,1.5,2.0}.csv`,
`results/load_cogentco_gnn_pooled.csv`,
`results/load_cogentco_pooled_summary.json`. Figure 7 regenerated
full-colour full-width with pooled Cogentco curve, other topologies
unchanged: `figures/figure7_load_sensitivity_color_full.png`.

Acceptance / SLA violation, mean (n = 15):

| Scale | Seed 11 acc | Seed 12 acc | Pooled acc | Pooled SLA |
|---|---:|---:|---:|---:|
| 0.5× | 0.580 | 0.724 | 0.652 | 0.064 |
| 1× | 0.375 | 0.530 | 0.452 | 0.074 |
| 1.5× | 0.288 | 0.438 | 0.363 | 0.070 |
| 2× | 0.238 | 0.381 | 0.310 | 0.070 |

Seed 12 dominates seed 11 at every load scale; pooled acceptance
degrades 0.652 → 0.310 from 0.5× to 2× and pooled SLA stays flat
≈0.064–0.074, still far below FFD at every scale. The §3.3 text
values 0.580 at 0.5× and Cogentco SLA ≈0.10 should be updated to
pooled 0.652 and ≈0.07. Chain-length Cogentco analysis remains
seed 11 only.
