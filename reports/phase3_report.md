# Phase 3 — Empirical strengthening (no retraining)

All runs reuse the Phase 2 protocol exactly: 30 evaluation streams
(seeds 101–130), horizon 1000, per-topology lambda/SLA from
`experiments/phase2/code/config.yaml`, same six metrics, mean ± 95% CI
over 30 stream-level values (RL stream value = mean over model seeds),
Wilcoxon signed-rank α = 0.05. Checkpoints (`ckpt_ep500.pt`) loaded
with `weights_only=True`. Phase 1/2 files were not modified; the
per-request re-evaluation reproduced Phase 2 `eval_all.csv` exactly
(max abs diff 0.0 on all 630 runs), which validates the logging hook.

## 1. Additional heuristic baselines (BFD, Random Fit)

Definitions follow `place_ffd` (VNFs sorted by normalised demand
descending; chain legs routed latency-shortest feasible; rollback-and-
reject). Only node choice differs: BFD picks the feasible node
minimising normalised leftover `(cpu_res−cpu)/8 + (mem_res−mem)/16`
(ties by ascending node id); Random Fit picks uniformly among feasible
nodes, RNG `default_rng(20000 + stream_seed)` per stream.

Acceptance ratio, mean ± 95% CI (n = 30 streams):

| Topology | FFD | BFD | Random Fit | Vanilla PPO | GNN-PPO |
|---|---:|---:|---:|---:|---:|
| Geant2012 | 0.651 ± 0.011 | 0.121 ± 0.005 | 0.529 ± 0.009 | 0.862 ± 0.006 | 0.783 ± 0.007 |
| Cogentco | 0.136 ± 0.003 | 0.132 ± 0.004 | 0.125 ± 0.003 | 0.167 ± 0.003 | 0.375 ± 0.004 |
| Uunet | 0.331 ± 0.017 | 0.643 ± 0.015 | 0.697 ± 0.008 | 0.765 ± 0.013 | 0.962 ± 0.004 |
| Abilene | 0.729 ± 0.025 | 0.670 ± 0.026 | 0.532 ± 0.024 | 0.842 ± 0.020 | 0.971 ± 0.010 |

GNN-PPO acceptance exceeds BFD and Random Fit on every topology
(Wilcoxon p ≤ 1.7e-6 in all eight comparisons). Two honest surprises:
BFD collapses on Geant2012 (0.121) — tightest-fit scatters chain VNFs
onto many partially used nodes, so every leg traverses the network and
bandwidth saturates — while on Uunet both BFD (0.643) and Random Fit
(0.697) roughly double FFD (0.331), showing FFD's first-fit node-id
order is itself a weak, topology-sensitive rule. Random Fit has the
worst latency and SLA violation everywhere (e.g. Cogentco 137.9 ms,
0.640), confirming placement locality, not just feasibility, drives
the SLA results. Full six-metric table: `results/summary_all_methods.json`.

## 2. Per-request logging and chain-length acceptance

517,383 request records (GNN-PPO, vanilla PPO, FFD; all model seeds,
30 streams, 4 topologies) in `results/per_request_log.csv`;
aggregates match the run-level CSV exactly. Acceptance by chain
length (pooled; full table `results/chain_length_acceptance.csv`):

- Acceptance falls monotonically with chain length for every method
  and topology. The gradient is steepest where the substrate is
  saturated: Cogentco FFD 0.208 (len 2) → 0.080 (len 5), vanilla PPO
  0.263 → 0.092; GNN-PPO degrades most gracefully, 0.432 → 0.320.
- On Uunet, GNN-PPO stays above 0.95 even at length 5 (0.954), while
  FFD falls 0.415 → 0.256.
- Geant2012 is the exception in level, not shape: vanilla PPO leads
  at every length (0.868 → 0.856) over GNN-PPO (0.791 → 0.774), but
  with SLA violation 0.429 vs 0.035 — it accepts long chains by
  routing them slowly.
- Abilene GNN-PPO is near ceiling at all lengths (0.976 → 0.963).

## 3. Load sensitivity (arrival-rate scale)

Scale 1.0 is Phase 2 data (not re-run). Acceptance:

| Topology | Method | 0.5× | 1× | 1.5× | 2× |
|---|---|---:|---:|---:|---:|
| Geant2012 | GNN-PPO | 0.835 | 0.783 | 0.736 | 0.688 |
| | Vanilla PPO | 0.904 | 0.862 | 0.735 | 0.603 |
| | FFD | 0.895 | 0.651 | 0.479 | 0.378 |
| Cogentco | GNN-PPO | 0.580 | 0.375 | 0.288 | 0.238 |
| | FFD | 0.219 | 0.136 | 0.103 | 0.084 |
| Uunet | GNN-PPO | 0.996 | 0.962 | 0.906 | 0.831 |
| | FFD | 0.434 | 0.331 | 0.280 | 0.241 |
| Abilene | GNN-PPO | 0.999 | 0.971 | 0.893 | 0.806 |
| | Vanilla PPO | 0.984 | 0.842 | 0.677 | 0.556 |
| | FFD | 0.921 | 0.729 | 0.585 | 0.499 |

GNN-PPO degrades most gracefully under load on every topology; at 2×
it still beats FFD at 1× on Uunet (0.831 vs 0.331) and Abilene
(0.806 vs 0.729). On Geant2012 vanilla PPO leads below ~1.5× but
crosses under GNN-PPO by 2× (0.603 vs 0.688). GNN-PPO SLA violation
rises only modestly with load (Geant2012 0.019 → 0.077; Cogentco
flat ≈ 0.10) and stays far below FFD at every scale.
Scope limit (explicit): Cogentco load runs use streams 101–115
(15 streams, GNN-PPO + FFD only); vanilla PPO load runs only on
Geant2012 + Abilene; Uunet load is GNN-PPO + FFD. Reason: 1.5 shared
CPU cores and Cogentco GNN ≈ 53 s/stream at 1×.

## 4. Figures

`figures/figure4_acceptance_{half,full}.png`,
`figure5_latency_sla_{half,full}.png`,
`figure6_energy_tradeoff_{half,full}.png`,
`figure7_load_sensitivity_{half,full}.png` — grayscale serif,
error bars 95% CI, half ≈ 3.1 in, full ≈ 6.3 in, 300 dpi.
Script: `experiments/phase3/code/make_figures_phase3.py`.

## 5. Failure analysis

- **Cogentco acceptance is low for everyone** (best 0.375): 197 nodes
  with load normalised to CPU capacity still leaves long ingress–
  egress paths; chain-length data show length-5 acceptance of only
  0.320 even for GNN-PPO, and load scaling shows the substrate is
  already saturated at 1× (0.580 at 0.5×). This is a substrate/load
  regime limit, not a policy defect alone; it is also the topology
  with a single GNN training seed, so inter-seed variance is unknown.
- **Geant2012 vanilla PPO wins acceptance, loses SLA**: 0.862 vs
  0.783 acceptance but 0.429 vs 0.035 SLA violation and 38.5 vs
  15.2 ms latency. Without graph structure it packs feasibly but
  routes slowly; the reward's SLA term is evidently easier for the
  GNN encoder to act on. Under 2× load its acceptance advantage
  disappears (0.603 vs 0.688).
- **Energy per accepted request** (kW·tu, stream-level mean):
  GNN-PPO is the most expensive learned method everywhere —
  Geant2012 10.87 vs FFD 7.12; Cogentco 15.89 vs 6.80; Uunet 9.76
  vs 7.76; Abilene 10.15 vs 8.15. Only Random Fit is worse
  (14.55–31.75). The acceptance/SLA gains are bought with energy;
  Figure 6 shows no topology where GNN-PPO dominates on both axes.
- **Long chains fail first**: acceptance drops with chain length for
  all methods (Section 2); the drop is mildest for GNN-PPO, which is
  consistent with attention over candidate nodes helping later chain
  positions, but length-5 Cogentco requests still fail ~68% of the
  time.
- **Abilene fragmentation remains non-significant** (Phase 2:
  GNN vs FFD p = 0.064, GNN vs MLP p = 0.428): on an 11-node
  substrate at these loads the operational fragmentation metric sits
  near its floor (~0.004–0.005) for all methods, so there is little
  signal to separate them; this should be stated, not hidden.
- **Heuristic fragility**: BFD's Geant2012 collapse (0.121) and
  FFD's Uunet weakness (0.331 vs Random 0.697) show classical
  bin-packing rules transfer poorly to chain embedding because they
  ignore leg routing; this strengthens the paper's motivation but
  BFD should be presented as a cautionary baseline, not a strawman —
  its definition is the standard tightest-fit rule.

## Runtime and limits

Wall time ≈ 3.5 h across three attempts on 1.5 shared CPU cores
(two silent kills under memory pressure; per-task checkpoint files in
`results/partial/` made the final resume lossless). Final completed
run segment: 5005 s. Limits: Cogentco GNN one training seed (as
Phase 2); load-sensitivity scope limits in Section 3; no retraining,
so attention ablation and Cogentco seed 2 remain future work.
