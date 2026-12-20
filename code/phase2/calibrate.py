"""Phase 2 calibration: per-topology latency distributions, load scaling,
and SLA ranges. Pure inspection of the substrates (no outcomes used),
so the rules below are defined from topology properties only.

Rules (documented here and in phase2_report.md):
- LOAD: arrival rate scales with total CPU capacity, Geant2012 as
  reference: lambda_topo = 0.5 * C_cpu(topo) / C_cpu(Geant2012).
  This keeps offered load per unit capacity constant across topologies
  (Phase 1 caveat b).
- SLA: per-request budget drawn U[sla_lo, sla_hi] with
  [sla_lo, sla_hi] = [20, 60] * (P50(D_topo) / P50(D_Geant2012)),
  where D is the distribution of all-pairs shortest-path latencies
  (latency-weighted, ignoring bandwidth). Rationale: the fixed
  [20, 60] ms range was empirically discriminative on Geant2012 in
  Phase 1 (FFD violation 13.1%), but infeasible on Cogentco (86%)
  because wide-area topologies have proportionally longer paths.
  Scaling the range by the topology's median all-pairs latency
  preserves the same relative difficulty on every topology
  (Phase 1 caveat c). The rule is defined from topology properties
  only; the resulting FFD violation rates are checked afterwards
  and reported, not tuned per-outcome.
"""
import json
import os
import sys

import numpy as np
import yaml

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P1 = os.path.join(BASE, '..', 'phase1')
P1BASE = P1
sys.path.insert(0, P1)

from code.topology import load_zoo_gml
from code.simulator import Substrate


def all_pairs_latency_stats(sub):
    g = sub.graph
    vals = []
    for src in g.nodes():
        lengths = __import__('networkx').single_source_dijkstra_path_length(
            g, src, weight='latency')
        for dst, v in lengths.items():
            if dst != src:
                vals.append(v)
    v = np.asarray(vals)
    return {q: float(np.percentile(v, q)) for q in (10, 25, 50, 75, 90, 99)}, float(v.max())


def main():
    with open(os.path.join(P1BASE, 'code', 'config.yaml')) as f:
        cfg = yaml.safe_load(f)
    topologies = ['Geant2012', 'Cogentco', 'Uunet', 'Abilene']
    out = {}
    ref_cpu = None
    for topo in topologies:
        g = load_zoo_gml(os.path.join(P1BASE, 'data', f'{topo}.gml'))
        sub = Substrate(g, cfg, cfg['seed_base'])
        qs, mx = all_pairs_latency_stats(sub)
        total_cpu = sub.total_cpu
        if topo == 'Geant2012':
            ref_cpu = total_cpu
        out[topo] = {
            'nodes': g.number_of_nodes(), 'edges': g.number_of_edges(),
            'total_cpu': total_cpu, 'total_mem': sub.total_mem,
            'latency_percentiles_ms': qs, 'latency_max_ms': mx,
        }
        print(f"{topo}: nodes={g.number_of_nodes()} total_cpu={total_cpu:.0f} "
              f"P50={qs[50]:.2f} P90={qs[90]:.2f} max={mx:.2f} ms")
    print()
    p50_ref = out['Geant2012']['latency_percentiles_ms'][50]
    for topo in topologies:
        qs = out[topo]['latency_percentiles_ms']
        lam = 0.5 * out[topo]['total_cpu'] / ref_cpu
        scale = qs[50] / p50_ref
        sla_lo = 20.0 * scale
        sla_hi = 60.0 * scale
        out[topo]['lambda_scaled'] = lam
        out[topo]['sla_scale'] = scale
        out[topo]['sla_ms'] = [sla_lo, sla_hi]
        out[topo]['requests_per_horizon1000'] = lam * 1000.0
        print(f"{topo}: lambda={lam:.3f} (~{lam*1000:.0f} req/1000tu) "
              f"SLA scale={scale:.2f} SLA=[{sla_lo:.1f}, {sla_hi:.1f}] ms")
    with open(os.path.join(BASE, 'results', 'calibration.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print('\nWrote results/calibration.json')


if __name__ == '__main__':
    main()
