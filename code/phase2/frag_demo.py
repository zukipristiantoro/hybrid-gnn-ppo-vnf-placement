"""Demonstrate the new fragmentation metric varies with load while the
Phase 1 normalised-HHI definition saturates. FFD on Geant2012 at four
arrival rates; old vs new fragmentation, time-averaged per run.
"""
import copy
import os
import sys

import numpy as np
import yaml

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, '..', 'phase1'))

from code.topology import load_zoo_gml
from code.simulator import Substrate, generate_requests, run_simulation
from code.ffd import place_ffd
from metrics2 import Substrate2

P1BASE = os.path.join(BASE, '..', 'phase1')


def place_worst_fit(substrate, req):
    """Spread policy: each VNF goes to the feasible node with the most
    residual capacity (worst fit). Links routed like FFD. Used only to
    test whether the new fragmentation metric discriminates policies."""
    from code.simulator import Placement
    nodes = sorted(substrate.graph.nodes())
    chosen = [None] * req.chain_len
    placed = []
    for i in range(req.chain_len):
        cpu, mem = req.vnf_cpu[i], req.vnf_mem[i]
        feas = [n for n in nodes if substrate.node_free(n, cpu, mem)]
        if not feas:
            for (nn, c, m) in placed:
                substrate.free_node(nn, c, m)
            return None
        pick = max(feas, key=lambda n: substrate.cpu_res[n] + substrate.mem_res[n])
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


def main():
    with open(os.path.join(P1BASE, 'code', 'config.yaml')) as f:
        cfg0 = yaml.safe_load(f)
    g = load_zoo_gml(os.path.join(P1BASE, 'data', 'Geant2012.gml'))
    print(f"{'lambda':>7} {'old_frag':>9} {'new_frag':>9} {'accept':>7} {'util':>6}")
    for lam in (0.1, 0.5, 1.0, 1.5):
        olds, news, accs, utils = [], [], [], []
        for seed in (1, 2, 3, 4, 5):
            cfg = copy.deepcopy(cfg0)
            cfg['simulation']['arrival_rate'] = lam
            sub_old = Substrate(g, cfg, cfg['seed_base'])
            reqs = generate_requests(sub_old, cfg, n_target=10000, seed=seed)
            r_old = run_simulation(sub_old, reqs, place_ffd, cfg)
            sub_new = Substrate2(g, cfg, cfg['seed_base'])
            reqs2 = generate_requests(sub_new, cfg, n_target=10000, seed=seed)
            r_new = run_simulation(sub_new, reqs2, place_ffd, cfg)
            olds.append(r_old['fragmentation'])
            news.append(r_new['fragmentation'])
            accs.append(r_old['acceptance_ratio'])
            utils.append(r_old['utilization'])
        print(f"{lam:7.1f} {np.mean(olds):9.3f} {np.mean(news):9.3f} "
              f"{np.mean(accs):7.3f} {np.mean(utils):6.3f}")
    print()
    print("Policy discrimination at lambda=0.5 (FFD first-fit vs worst-fit spread):")
    print(f"{'policy':>10} {'new_frag':>9} {'accept':>7} {'util':>6}")
    for name, fn in (('FFD', place_ffd), ('worstfit', place_worst_fit)):
        news, accs, utils = [], [], []
        for seed in (1, 2, 3, 4, 5):
            cfg = copy.deepcopy(cfg0)
            cfg['simulation']['arrival_rate'] = 0.5
            sub = Substrate2(g, cfg, cfg['seed_base'])
            reqs = generate_requests(sub, cfg, n_target=10000, seed=seed)
            r = run_simulation(sub, reqs, fn, cfg)
            news.append(r['fragmentation'])
            accs.append(r['acceptance_ratio'])
            utils.append(r['utilization'])
        print(f"{name:>10} {np.mean(news):9.4f} {np.mean(accs):7.3f} {np.mean(utils):6.3f}")


if __name__ == '__main__':
    main()
