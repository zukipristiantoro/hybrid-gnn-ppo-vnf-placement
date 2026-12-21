"""Phase 3 heuristic baselines: Best Fit Decreasing (BFD) and Random Fit.

Both follow the Phase 1 place_ffd pattern exactly (experiments/phase1/
code/ffd.py): VNFs sorted by normalised total demand (cpu/8 + mem/16)
descending, chain legs routed in chain order via the latency-shortest
path whose links all have residual bandwidth >= demand, whole request
rejected with full rollback if any VNF or leg is infeasible.

Only the node-choice rule differs from FFD:
- BFD: among feasible nodes, pick the one minimising the normalised
  leftover after placement, (cpu_res-cpu)/8 + (mem_res-mem)/16;
  ties broken by ascending node id (sorted order, strict <).
- Random Fit: pick uniformly at random among feasible nodes, using a
  caller-supplied numpy Generator (seeded per evaluation stream in
  run_phase3.py so runs are reproducible).
"""
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, '..', '..', 'phase1'))
from code.simulator import Placement  # noqa: E402


def _demand_score(cpu, mem):
    return cpu / 8.0 + mem / 16.0


def _place(substrate, req, choose):
    """Shared placement skeleton identical to place_ffd; `choose`
    maps (substrate, feasible_nodes, cpu, mem) -> node."""
    nodes = sorted(substrate.graph.nodes())
    order = sorted(range(req.chain_len),
                   key=lambda i: _demand_score(req.vnf_cpu[i],
                                               req.vnf_mem[i]),
                   reverse=True)
    chosen = [None] * req.chain_len
    placed = []
    for i in order:
        cpu, mem = req.vnf_cpu[i], req.vnf_mem[i]
        feasible = [n for n in nodes if substrate.node_free(n, cpu, mem)]
        if not feasible:
            for (nn, c, m) in placed:
                substrate.free_node(nn, c, m)
            return None
        pick = choose(substrate, feasible, cpu, mem)
        substrate.alloc_node(pick, cpu, mem)
        placed.append((pick, cpu, mem))
        chosen[i] = pick
    legs = [req.ingress] + chosen + [req.egress]
    paths = []
    total_lat = 0.0
    for k in range(len(legs) - 1):
        bw = req.vlink_bw[k]
        path, lat = substrate.shortest_path(legs[k], legs[k + 1], bw)
        if path is None:
            for (nn, c, m) in placed:
                substrate.free_node(nn, c, m)
            for pth, b in paths:
                for a, b2 in zip(pth[:-1], pth[1:]):
                    substrate.free_link(a, b2, b)
            return None
        for a, b in zip(path[:-1], path[1:]):
            substrate.alloc_link(a, b, bw)
        paths.append((path, bw))
        total_lat += lat
    pl = Placement(req, chosen, paths)
    pl.latency = total_lat
    return pl


def _choose_best_fit(substrate, feasible, cpu, mem):
    best, best_leftover = None, None
    for n in feasible:  # ascending node id; strict < keeps first on tie
        leftover = ((substrate.cpu_res[n] - cpu) / 8.0
                    + (substrate.mem_res[n] - mem) / 16.0)
        if best_leftover is None or leftover < best_leftover:
            best, best_leftover = n, leftover
    return best


def place_bfd(substrate, req):
    return _place(substrate, req, _choose_best_fit)


def make_place_random(rng):
    def choose_random(substrate, feasible, cpu, mem):
        return feasible[int(rng.integers(len(feasible)))]
    def place_random(substrate, req):
        return _place(substrate, req, choose_random)
    return place_random
