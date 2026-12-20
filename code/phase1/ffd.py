"""First Fit Decreasing (FFD) baseline for VNF placement / SFC embedding.

Algorithm (Phase 1 definition):
1. Sort the VNFs of the request by normalised total demand
   (cpu/8 + mem/16) in descending order.
2. Place each VNF, in that order, on the first feasible node (ascending
   node id) whose residual CPU and memory cover the demand.
3. Connect consecutive VNFs in CHAIN order (plus ingress -> first VNF
   and last VNF -> egress) via the latency-shortest path whose links all
   have residual bandwidth >= the virtual-link demand.
4. If any VNF or any link is infeasible, reject the whole request and
   roll back all partial allocations made for it.
"""
from .simulator import Placement


def _demand_score(cpu, mem):
    return cpu / 8.0 + mem / 16.0


def place_ffd(substrate, req):
    nodes = sorted(substrate.graph.nodes())
    order = sorted(range(req.chain_len),
                   key=lambda i: _demand_score(req.vnf_cpu[i], req.vnf_mem[i]),
                   reverse=True)
    chosen = [None] * req.chain_len
    placed = []  # (node, cpu, mem) for rollback
    for i in order:
        cpu, mem = req.vnf_cpu[i], req.vnf_mem[i]
        pick = None
        for n in nodes:
            if substrate.node_free(n, cpu, mem):
                pick = n
                break
        if pick is None:
            for (nn, c, m) in placed:
                substrate.free_node(nn, c, m)
            return None
        substrate.alloc_node(pick, cpu, mem)
        placed.append((pick, cpu, mem))
        chosen[i] = pick
    # chain legs: ingress -> vnf0 -> vnf1 ... -> vnfN-1 -> egress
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
