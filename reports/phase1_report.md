# Phase 1 Report — Data + Simulator + FFD Baseline

Paper: "AI-Driven Resource Provisioning in NFV Environments for Network
Infrastructure Optimization" (hybrid GNN-PPO, target BEEI).
Phase 1 only: real data acquisition, pure-Python NFVI simulator, FFD
baseline, six metrics, pilot runs (10 per topology).

**Honesty note:** this is a Python re-implementation of the environment
described in the paper (Sec. 2.2–2.3, 2.7). NS-3 and OpenStack were NOT
used. If the paper keeps claiming NS-3/OpenStack, that claim is not
supported by this pipeline and the Method text must be adjusted.

## 1. Environment

- Python 3.12.3, venv at `phase1/venv/` (created 2026-12-10).
- Installed via pip: networkx 3.7, numpy 2.5.5, pandas 3.1.2,
  scipy 1.18.1, pyyaml (version as installed by pip on 2026-12-10).

## 2. Data sources (all public, downloaded 2026-12-10)

### 2.1 Internet Topology Zoo — SUCCESS (4 topologies)

- Original site https://topology-zoo.org/files/Geant2012.gml returns
  "Empty reply from server" from this VM, so the project's own long-term
  mirror was used: https://github.com/mroughan/InternetTopologyZoo
  (`gml/` directory; also archived on figshare, DOI 10.25909/30153949).
  Citation: Knight et al., "The Internet Topology Zoo", IEEE JSAC 29(9), 2011.
- Files in `data/`:

| File | Nodes | Edges | Connected | LinkSpeed present |
|---|---|---|---|---|
| Geant2012.gml | 40 | 61 | yes | 39 edges, 155 Mbit/s – 10 Gbit/s |
| Cogentco.gml | 197 | 243 | yes | no |
| Uunet.gml | 49 | 84 | yes | no |
| Abilene.gml | 11 | 14 | yes | no |

- Parsing notes: `networkx.read_gml` fails on these files out of the box
  (nodes keyed by `id`, not `label`; Cogentco contains parallel edges).
  `code/topology.py::load_zoo_gml` parses with `label='id'` and drops
  duplicate parallel-edge blocks (Cogentco: 245 blocks -> 243 edges,
  first occurrence kept). Node lat/lon/country attributes are preserved.
- Geant2012 link capacities use the real `LinkSpeedRaw` values
  (bit/s -> Mbit/s). Other topologies have no LinkSpeed, so bandwidth is
  assigned by config (see Sec. 3).

### 2.2 SNDLib traffic matrices — SUCCESS (parsed, used for calibration)

- Original site https://sndlib.zib.de only serves a meta-refresh page to
  curl, so the current mirror was used: https://sndlib.put.poznan.pl/
  Files: `data/sndlib_geant.txt`, `data/sndlib_abilene.txt`
  (native format, `download/sndlib-networks-native/`).
- Parsed with `code/topology.py::parse_sndlib_native`:

| Instance | Nodes | Links | Demands | Unit | Demand (Mbit/s): min / mean / median / p90 / max |
|---|---|---|---|---|---|
| geant | 22 | 36 | 462 | Mbit/s | 1.0 / 6,493.5 / 699.5 / 14,145.2 / 241,173.0 |
| abilene | 12 | 15 | 132 | Mbit/s | 233.0 / 22,727.3 / 7,559.0 / 37,108.7 / 424,969.0 |

- Use in Phase 1: the SNDLib demand **distribution** (heavy-tailed,
  median ~700 Mbit/s for geant) was used to justify the synthetic
  per-virtual-link bandwidth range (50–500 Mbit/s, i.e. the low end of
  real demands scaled to our substrate). Demands are NOT replayed
  directly: SNDLib node sets (22/12 nodes) do not match the Zoo
  topologies, and raw values (up to 425 Gbit/s) exceed our link
  capacities. Direct SNDLib trace replay is a Phase 2 option.

### 2.3 CAIDA traces — SKIPPED (deferred)

CAIDA packet traces are access-restricted (application required) and
are not needed for the Phase 1 pilot. The paper's Method text mentions
them only as a "packet-level traffic pattern reference". Deferred to
Phase 2 (decide then whether MAWI-style open traces or synthetic
packet patterns are an acceptable substitute, and say so in the paper).

## 3. Parameter choices (paper does not specify these)

All in `code/config.yaml`. Summary:

| Item | Choice |
|---|---|
| Horizon / arrival rate | 1000 time units; Poisson lambda = 0.5 -> ~500 requests/run |
| Holding time | exponential, mean 100 time units (assumption added: the paper states no holding-time model; without releases the substrate fills and acceptance -> 0) |
| Node CPU / memory capacity | uniform [40, 80] / [80, 160] units, drawn once per topology (seed 1000) |
| Link bandwidth | Geant2012: real LinkSpeed; else uniform [1000, 10000] Mbit/s |
| Link latency | propagation from node lat/lon (fiber 2e5 km/s) + 0.5 ms/hop; else uniform [1, 5] ms |
| Chain length | uniform integer [2, 5] VNFs |
| Per-VNF CPU / memory demand | uniform [2, 8] / [4, 16] units |
| Per-virtual-link bandwidth demand | uniform [50, 500] Mbit/s |
| SLA latency threshold | uniform [20, 60] ms |
| Energy model | P = 100 + (250-100)*cpu_util W if node hosts >=1 VNF, else 0 W (optimistic consolidation model) |
| Run seeds | request streams 1..10; substrate seed fixed at 1000 |

## 4. Simulator design (`code/simulator.py`)

Discrete-event simulation over the horizon. State: residual CPU/memory
per node, residual bandwidth + latency per link (paper Sec. 2.3).
Events: Poisson arrivals and exponential departures. On arrival the
placement function (here FFD) is invoked; on acceptance, resources are
allocated and a departure event is scheduled; on departure, resources
are released. End-to-end latency = sum of link latencies along the
embedded path, including ingress -> first VNF and last VNF -> egress
legs. Metrics are time-weighted (sampled at every event).

## 5. FFD baseline (`code/ffd.py`)

1. Sort the request's VNFs by normalised demand (cpu/8 + mem/16),
   descending.
2. Place each VNF on the first feasible node (ascending node id) with
   residual CPU and memory covering the demand.
3. Connect consecutive VNFs in chain order (plus ingress/egress legs)
   via the latency-shortest path whose links all have residual
   bandwidth >= the virtual-link demand.
4. If any VNF or link is infeasible, reject the whole request and roll
   back all partial allocations.

## 6. Metric definitions (exact)

1. **Acceptance ratio** = accepted requests / total requests.
2. **Resource utilization** = time-averaged mean of CPU utilisation
   (used CPU / total CPU) and memory utilisation, sampled at events.
3. **Fragmentation rate** = time-averaged normalised Herfindahl index
   of free capacity, averaged over CPU and memory:
   frag = (1 - sum_i (free_i/total_free)^2) / (1 - 1/N), 0 = all free
   capacity on one node, 1 = perfectly evenly scattered.
4. **End-to-end latency** = mean over accepted requests of embedded-path
   latency (ms).
5. **Energy consumption** = total integral of node power over the run,
   in kW x time-units (1 kW x tu = 1000 W x tu). (With horizon = 1000 tu
   this is numerically equal to mean power in W.)
6. **SLA violation rate** = accepted requests with latency > their SLA
   threshold, divided by accepted requests.

## 7. FFD results (pilot: 10 runs per topology, mean +/- 95% CI)

Runner: `code/run_phase1.py`. Per-run data: `results/ffd_results.csv`
(40 runs); summary: `results/ffd_summary.json`. ~500 requests/run.

| Topology | Nodes/edges | Acceptance | Utilization | Fragmentation | Latency (ms) | Energy (kW·tu) | SLA viol. |
|---|---|---|---|---|---|---|---|
| Geant2012 | 40/61 | 0.625 ± 0.021 | 0.210 ± 0.004 | 0.993 ± 0.000 | 23.58 ± 0.33 | 2310.2 ± 36.5 | 0.131 ± 0.014 |
| Cogentco | 197/243 | 0.411 ± 0.017 | 0.027 ± 0.001 | 1.000 ± 0.000 | 87.42 ± 2.94 | 1575.2 ± 58.4 | 0.861 ± 0.018 |
| Uunet | 49/84 | 0.355 ± 0.041 | 0.097 ± 0.016 | 0.998 ± 0.000 | 34.59 ± 1.25 | 1486.0 ± 239.3 | 0.358 ± 0.028 |
| Abilene | 11/14 | 0.372 ± 0.021 | 0.420 ± 0.025 | 0.941 ± 0.005 | 35.53 ± 0.67 | 1419.9 ± 69.4 | 0.370 ± 0.018 |

Reading the results (all honest observations, not tuning):

- Acceptance 0.36–0.62: the load calibration works — FFD neither
  accepts everything nor rejects everything, so the metrics
  discriminate across topologies. Geant2012 is the most favourable
  substrate for FFD (real link capacities, compact European geography).
- Cogentco latency 87 ms / SLA violation 86%: Cogentco spans
  USA+Europe, so even latency-shortest paths are long; the uniform
  SLA range [20, 60] ms is infeasible for most transatlantic paths.
  This is a real interaction between topology diameter and the SLA
  range, not a bug. Phase 2 should consider per-topology SLA
  calibration or report per-topology SLA ranges.
- Fragmentation saturates at 0.94–1.00 everywhere: the normalised-HHI
  definition is insensitive at the low utilizations of this pilot
  (free capacity is nearly evenly spread by construction). It barely
  discriminates. Phase 2 should add a load-sensitive definition, e.g.
  the fraction of rejections caused by per-node fragmentation despite
  sufficient aggregate free capacity.
- Load is NOT normalised per topology size: the same ~500 requests hit
  11-node Abilene (utilisation 0.42) and 197-node Cogentco
  (utilisation 0.027). Cross-topology comparisons of utilisation and
  energy therefore partly reflect size, not algorithm quality. Phase 2
  should scale the arrival rate to substrate size (or report load per
  node) when comparing across topologies.
- Uunet shows the widest run-to-run spread (acceptance CI ±0.041,
  energy CI ±239): worth checking whether a few seeds hit a
  bottleneck link; not investigated in Phase 1.

## 8. What is deferred (not done in Phase 1)

- CAIDA traces (access-restricted; see Sec. 2.3).
- Direct SNDLib demand replay (distribution used for calibration only).
- Full 30 runs per topology (paper Sec. 2.7 wants 30; pilot used 10).
- GNN-PPO implementation and training (Phase 2).
- Other baselines: Wang et al. DRL, DIADD, Hamdan et al. (need the
  original papers; the paper's reference list is still the template's
  placeholder refs, so the real citations must be written first).
- Wilcoxon signed-rank tests (need a second method to compare against).
- Any edit to the Google Doc / paper text.

## 9. Next steps for Phase 2

1. Decide the fragmentation metric (add the operational definition
   from Sec. 7) and whether to normalise load per topology size.
2. Decide the SLA treatment for wide-area topologies (Cogentco).
3. Implement GNN-PPO (PyTorch; hyperparams from paper Table 2:
   lr 3e-4, clip 0.2, GAE 0.95, gamma 0.99, batch 64, K=10, 5000
   episodes, Adam, 3 GNN layers, 4 attention heads, hidden 128).
   Pilot first on Geant2012 (smallest useful topology, real link
   capacities), then scale.
4. Reimplement or approximate the three DRL baselines (needs their
   papers); at minimum compare GNN-PPO vs FFD and vs a PPO-without-GNN
   ablation.
5. Scale to 30 runs, add Wilcoxon tests, write Results & Discussion,
   Conclusion, real references, and the mandatory BEEI statements.
6. Reconcile the Method text with what was actually run (Python
   simulator, not NS-3/OpenStack) before submission.

## 10. File map

- `code/config.yaml` — all parameter choices
- `code/topology.py` — Zoo GML + SNDLib native loaders
- `code/simulator.py` — discrete-event NFVI simulator + metrics
- `code/ffd.py` — FFD baseline
- `code/run_phase1.py` — runner (10 runs x 4 topologies)
- `data/Geant2012.gml`, `data/Cogentco.gml`, `data/Uunet.gml`,
  `data/Abilene.gml` — Topology Zoo (mroughan/InternetTopologyZoo)
- `data/sndlib_geant.txt`, `data/sndlib_abilene.txt` — SNDLib native
- `results/ffd_results.csv`, `results/ffd_summary.json` — FFD results
- `venv/` — Python 3.12.3 venv (networkx 3.7, numpy 2.5.5,
  pandas 3.1.2, scipy 1.18.1, pyyaml)
