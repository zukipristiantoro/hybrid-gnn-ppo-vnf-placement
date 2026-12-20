"""Gym-like environment wrapping the Phase 1 simulator for RL training.

MDP (paper Sec. 2.3), implemented exactly as described:
- State: NFVI graph (per-node residual CPU/memory, per-edge residual
  bandwidth + latency) + pending VNF request (demands, SLA, position).
- Action: discrete selection of a physical node for the next VNF.
  Infeasible nodes are MASKED (never selectable).
- Step: place one VNF and route the leg from the previous node.
- Episode: a fixed stream of SFC requests (training: 100 requests;
  evaluation: one horizon-1000 stream). Requests hold resources for an
  exponentially distributed holding time, then release them (Phase 1
  assumption). Time advances only between requests.
- Reward: composite of Eq. (1) — components named by the paper, weights
  chosen here (paper gives none) and recorded in config.yaml:
  step: w_util*dU - w_frag*dF - w_energy*dP - w_lat*(leg_lat/SLA)
  request end: +w_accept (accepted), +w_accept+w_sla_viol (accepted but
  SLA violated), +w_reject (rejected).

Routing: k=5 latency-shortest loopless paths per node pair, precomputed
lazily and cached; a leg uses the first cached path whose links all have
residual BW >= demand, else an exact bandwidth-constrained Dijkstra.
This preserves Phase 1 FFD semantics (latency-shortest feasible path)
whenever the true shortest feasible path is among the 5 shortest
latency paths (verified by test_routing.py).

Metrics use the Phase 2 rules: new operational fragmentation
(metrics2.Substrate2), per-topology arrival rate and SLA range
(config.yaml / calibration.json). Time-weighted integrators mirror
Phase 1 run_simulation, so evaluation numbers are directly comparable
to the re-run FFD baseline.
"""
import copy
import heapq
import os
import sys

import networkx as nx
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, '..', 'phase1'))

from code.simulator import (  # noqa: E402
    Placement, generate_requests, haversine_km)
from metrics2 import Substrate2  # noqa: E402


class VNFEnv:
    def __init__(self, topo_name, cfg1, cfg2, data_dir, seed=11,
                 n_requests=None, horizon=None, stream_seed=11):
        """topo_name: e.g. 'Geant2012'. cfg1: Phase 1 config dict.
        cfg2: Phase 2 config dict. n_requests: requests per episode
        (None = whole horizon stream). horizon: time units of the
        stream (None = cfg2 horizon_eval). stream_seed: request RNG."""
        self.topo = topo_name
        self.cfg1 = cfg1
        self.cfg2 = cfg2
        self.seed = seed
        self.stream_seed = stream_seed
        topo_cfg = cfg2['topologies'][topo_name]
        self.lam = float(topo_cfg['lambda'])
        self.sla_range = [float(x) for x in topo_cfg['sla_ms']]
        # per-topology Phase 1 config overrides
        self.cfg = copy.deepcopy(cfg1)
        self.cfg['simulation']['arrival_rate'] = self.lam
        self.cfg['requests']['sla_latency_ms'] = self.sla_range
        self.horizon = float(horizon if horizon is not None
                             else cfg2['simulation']['horizon_eval'])
        self.cfg['simulation']['horizon'] = self.horizon
        self.n_requests = n_requests
        # --- substrate (fixed seed, same as Phase 1) ---
        sys.path.insert(0, os.path.join(BASE, '..', 'phase1'))
        from code.topology import load_zoo_gml
        g = load_zoo_gml(os.path.join(data_dir, f'{topo_name}.gml'))
        self.zoo_graph = g  # pristine Zoo graph; resets rebuild from this
        frag_cfg = cfg2['fragmentation']
        self.sub = Substrate2(g, self.cfg, cfg1['seed_base'], frag_cfg)
        self.nodes = sorted(self.sub.graph.nodes())
        self.n_nodes = len(self.nodes)
        self.idx = {n: i for i, n in enumerate(self.nodes)}
        self.cpu_cap = np.array([self.sub.cpu_cap[n] for n in self.nodes])
        self.mem_cap = np.array([self.sub.mem_cap[n] for n in self.nodes])
        # --- static graph data ---
        self.edge_list = []  # (i, j) directed arcs
        for u, v in self.sub.graph.edges():
            self.edge_list.append((self.idx[u], self.idx[v]))
            self.edge_list.append((self.idx[v], self.idx[u]))
        self.edge_index = np.array(self.edge_list, dtype=np.int64).T  # (2, E)
        self.edge_lat = np.array(
            [self.sub.graph[self.nodes[u]][self.nodes[v]]['latency']
             for (u, v) in self.edge_list], dtype=np.float64)
        self.edge_bw_cap = np.array(
            [self.sub.graph[self.nodes[u]][self.nodes[v]]['bw_cap']
             for (u, v) in self.edge_list], dtype=np.float64)
        # all-pairs shortest-path latency (ignoring BW), for state features
        self.sp_lat = np.full((self.n_nodes, self.n_nodes), np.inf)
        for s in range(self.n_nodes):
            lengths = nx.single_source_dijkstra_path_length(
                self.sub.graph, self.nodes[s], weight='latency')
            for t, v in lengths.items():
                self.sp_lat[s, self.idx[t]] = v
        np.fill_diagonal(self.sp_lat, 0.0)
        finite = self.sp_lat[np.isfinite(self.sp_lat)]
        self.lat_max = float(finite.max()) if len(finite) else 1.0
        self._kpaths = {}  # (i, j) -> list of node-index paths
        self._k = int(cfg2['routing']['k_shortest'])
        # reward weights
        rw = cfg2['reward']
        self.w_accept = rw['w_accept']
        self.w_reject = rw['w_reject']
        self.w_sla = rw['w_sla_viol']
        self.w_util = rw['w_util']
        self.w_frag = rw['w_frag']
        self.w_energy = rw['w_energy']
        self.w_lat = rw['w_lat']
        self.reset()

    # ---------------- routing ----------------
    def _k_shortest(self, i, j):
        """k latency-shortest loopless paths (node-index lists), cached."""
        key = (i, j)
        if key in self._kpaths:
            return self._kpaths[key]
        if i == j:
            self._kpaths[key] = [[i]]
            return self._kpaths[key]
        try:
            gen = nx.shortest_simple_paths(
                self.sub.graph, self.nodes[i], self.nodes[j],
                weight='latency')
            paths = []
            for p in gen:
                paths.append([self.idx[n] for n in p])
                if len(paths) >= self._k:
                    break
        except nx.NetworkXNoPath:
            paths = []
        self._kpaths[key] = paths
        return paths

    def _route_leg(self, i, j, bw):
        """Route one leg (node indices). Returns (path_idx_list, latency)
        or (None, inf). Allocates link bandwidth on success."""
        if i == j:
            return [i], 0.0
        for path in self._k_shortest(i, j):
            ok = True
            for a, b in zip(path[:-1], path[1:]):
                na, nb = self.nodes[a], self.nodes[b]
                if self.sub.graph[na][nb]['bw_res'] < bw:
                    ok = False
                    break
            if ok:
                lat = 0.0
                for a, b in zip(path[:-1], path[1:]):
                    na, nb = self.nodes[a], self.nodes[b]
                    self.sub.alloc_link(na, nb, bw)
                    lat += self.sub.graph[na][nb]['latency']
                return path, lat
        # fallback: exact bandwidth-constrained Dijkstra
        path_nodes, lat = self.sub.shortest_path(
            self.nodes[i], self.nodes[j], bw)
        if path_nodes is None:
            return None, float('inf')
        path = [self.idx[n] for n in path_nodes]
        for a, b in zip(path[:-1], path[1:]):
            self.sub.alloc_link(self.nodes[a], self.nodes[b], bw)
        return path, lat

    # ---------------- episode handling ----------------
    def reset(self):
        self.sub = Substrate2(self.zoo_graph, self.cfg,
                              self.cfg1['seed_base'],
                              self.cfg2['fragmentation'])
        reqs = generate_requests(self.sub, self.cfg, n_target=100000,
                                 seed=self.stream_seed)
        if self.n_requests is not None:
            reqs = reqs[:self.n_requests]
        if not reqs:
            raise RuntimeError('empty request stream')
        self.requests = reqs
        self.req_ptr = 0
        self.departures = []  # heap (depart, counter, Placement)
        self._counter = 0
        self.time = reqs[0].arrival if reqs else 0.0
        # integrators (mirror Phase 1 run_simulation)
        self.last_t = 0.0
        self.int_cpu = self.int_mem = self.int_frag = self.int_pow = 0.0
        self.int_active = 0.0
        self.n_req = 0
        self.n_acc = 0
        self.latencies = []
        self.sla_viol = 0
        self.ep_return = 0.0
        self.ep_steps = 0
        self.rej_pos = {}     # chain position -> # rejections there
        self.acc_by_len = {}  # chain_len -> [accepted, total]
        ok, n_rej = self._start_request()
        if not ok:
            raise RuntimeError('stream exhausted at reset')
        self.ep_return += n_rej * self.w_reject
        return self._obs()

    def _sample(self, t):
        dt = t - self.last_t
        if dt > 0:
            uc, um = self.sub.utilisation()
            self.int_cpu += uc * dt
            self.int_mem += um * dt
            self.int_frag += self.sub.fragmentation() * dt
            self.int_pow += self.sub.power_w() * dt
            self.int_active += self.sub.active_nodes() * dt
            self.last_t = t

    def _release_due(self, t):
        while self.departures and self.departures[0][0] <= t:
            _, _, pl = heapq.heappop(self.departures)
            req = pl.req
            for k, node in enumerate(pl.nodes):
                self.sub.free_node(node, req.vnf_cpu[k], req.vnf_mem[k])
            for path, bw in pl.paths:
                for a, b in zip(path[:-1], path[1:]):
                    self.sub.free_link(a, b, bw)

    def _start_request(self):
        """Position at the next request; auto-reject requests with no
        feasible node for their first VNF. Returns (ok, n_auto_rejected);
        ok=False when the stream is exhausted. Callers must add
        n_auto_rejected * w_reject to the step reward."""
        n_rej = 0
        while self.req_ptr < len(self.requests):
            req = self.requests[self.req_ptr]
            self._sample(req.arrival)
            self._release_due(req.arrival)
            self.time = req.arrival
            self.cur_req = req
            self.pos = 0
            self.placed_nodes = []   # node indices in chain order
            self.placed_paths = []   # (path_idx_list, bw)
            self.acc_lat = 0.0
            self.prev_idx = self.idx[req.ingress]
            self.n_req += 1
            if self._feasible_mask().any():
                return True, n_rej
            # no node can host even the first VNF: reject outright
            n_rej += 1
            self._tally(False, 0)
            self.req_ptr += 1
        return False, n_rej

    def _tally(self, accepted, rej_pos):
        """Per-request diagnostics: acceptance by chain length and
        rejection position (0 = first VNF, chain_len = egress leg)."""
        L = self.cur_req.chain_len
        a = self.acc_by_len.setdefault(L, [0, 0])
        a[1] += 1
        if accepted:
            a[0] += 1
        else:
            self.rej_pos[rej_pos] = self.rej_pos.get(rej_pos, 0) + 1

    def _feasible_mask(self):
        req = self.cur_req
        cpu = req.vnf_cpu[self.pos]
        mem = req.vnf_mem[self.pos]
        mask = np.zeros(self.n_nodes, dtype=bool)
        for i, n in enumerate(self.nodes):
            if self.sub.node_free(n, cpu, mem):
                mask[i] = True
        return mask

    def _rollback(self):
        req = self.cur_req
        for k, node_idx in enumerate(self.placed_nodes):
            self.sub.free_node(self.nodes[node_idx],
                               req.vnf_cpu[k], req.vnf_mem[k])
        for path, bw in self.placed_paths:
            for a, b in zip(path[:-1], path[1:]):
                self.sub.free_link(self.nodes[a], self.nodes[b], bw)

    # ---------------- observations ----------------
    def _obs(self):
        req = self.cur_req
        cpu_res = np.array([self.sub.cpu_res[n] for n in self.nodes])
        mem_res = np.array([self.sub.mem_res[n] for n in self.nodes])
        bw_res = np.array(
            [self.sub.graph[self.nodes[u]][self.nodes[v]]['bw_res']
             for (u, v) in self.edge_list], dtype=np.float64)
        node_feats = np.zeros((self.n_nodes, 7), dtype=np.float64)
        node_feats[:, 0] = cpu_res / self.cpu_cap
        node_feats[:, 1] = mem_res / self.mem_cap
        node_feats[:, 2] = req.vnf_cpu[self.pos] / 8.0
        node_feats[:, 3] = req.vnf_mem[self.pos] / 16.0
        node_feats[:, 4] = req.vlink_bw[self.pos] / 500.0
        node_feats[:, 5] = np.clip(
            self.sp_lat[self.prev_idx, :] / self.lat_max, 0.0, 1.0)
        node_feats[self.prev_idx, 6] = 1.0
        edge_attr = np.zeros((len(self.edge_list), 2), dtype=np.float64)
        edge_attr[:, 0] = bw_res / self.edge_bw_cap
        edge_attr[:, 1] = self.edge_lat / self.lat_max
        uc, um = self.sub.utilisation()
        glob = np.array([
            self.pos / max(req.chain_len, 1),
            (req.chain_len - self.pos) / max(req.chain_len, 1),
            min(self.acc_lat / max(req.sla_ms, 1e-9), 2.0),
            uc, um], dtype=np.float64)
        return {
            'node_feats': node_feats,
            'edge_index': self.edge_index,
            'edge_attr': edge_attr,
            'mask': self._feasible_mask(),
            'global': glob,
        }

    def _metrics_snapshot(self):
        uc, um = self.sub.utilisation()
        return (uc + um) / 2.0, self.sub.fragmentation(), \
            self.sub.power_w() / (self.n_nodes * 250.0)

    # ---------------- step ----------------
    def step(self, action):
        req = self.cur_req
        mask = self._feasible_mask()
        assert mask[action], f"infeasible action {action} selected"
        u0, f0, p0 = self._metrics_snapshot()
        node = self.nodes[action]
        cpu, mem = req.vnf_cpu[self.pos], req.vnf_mem[self.pos]
        self.sub.alloc_node(node, cpu, mem)
        leg_bw = req.vlink_bw[self.pos]
        path, lat = self._route_leg(self.prev_idx, action, leg_bw)
        reward = 0.0
        done = False
        if path is None:
            # link infeasible: roll back this request entirely
            self.sub.free_node(node, cpu, mem)
            self._rollback()
            self._tally(False, self.pos)
            reward += self.w_reject
            self.ep_return += self.w_reject
            self.req_ptr += 1
            ok, n_rej = self._start_request()
            reward += n_rej * self.w_reject
            self.ep_return += n_rej * self.w_reject
            if not ok:
                return None, reward, True, {}
            return self._obs(), reward, False, {}
        self.placed_nodes.append(action)
        self.placed_paths.append((path, leg_bw))
        self.acc_lat += lat
        self.prev_idx = action
        u1, f1, p1 = self._metrics_snapshot()
        reward += (self.w_util * (u1 - u0)
                   - self.w_frag * (f1 - f0)
                   - self.w_energy * (p1 - p0)
                   - self.w_lat * (lat / max(req.sla_ms, 1e-9)))
        self.ep_return += reward
        self.ep_steps += 1
        self.pos += 1
        if self.pos < req.chain_len:
            if not self._feasible_mask().any():
                # next VNF cannot be placed anywhere: reject, roll back
                self._rollback()
                self._tally(False, self.pos)
                reward += self.w_reject
                self.ep_return += self.w_reject
                self.req_ptr += 1
                ok, n_rej = self._start_request()
                reward += n_rej * self.w_reject
                self.ep_return += n_rej * self.w_reject
                if not ok:
                    return None, reward, True, {}
            return self._obs(), reward, done, {}
        # chain complete: route final leg to egress
        egr = self.idx[req.egress]
        fpath, flat = self._route_leg(self.prev_idx, egr,
                                      req.vlink_bw[req.chain_len])
        if fpath is None:
            self._rollback()
            self._tally(False, req.chain_len)
            reward += self.w_reject
            self.ep_return += self.w_reject
        else:
            self.placed_paths.append((fpath, req.vlink_bw[req.chain_len]))
            self.acc_lat += flat
            pl = Placement(req, [self.nodes[i] for i in self.placed_nodes],
                           [([self.nodes[i] for i in p], b)
                            for p, b in self.placed_paths])
            pl.latency = self.acc_lat
            pl.depart = req.arrival + req.holding
            self._counter += 1
            heapq.heappush(self.departures,
                           (pl.depart, self._counter, pl))
            self.n_acc += 1
            self._tally(True, -1)
            self.latencies.append(self.acc_lat)
            r_acc = self.w_accept
            if self.acc_lat > req.sla_ms:
                self.sla_viol += 1
                r_acc += self.w_sla
            reward += r_acc
            self.ep_return += r_acc
        self.req_ptr += 1
        ok, n_rej = self._start_request()
        reward += n_rej * self.w_reject
        self.ep_return += n_rej * self.w_reject
        if not ok:
            return None, reward, True, {}
        return self._obs(), reward, False, {}

    # ---------------- episode summary ----------------
    def episode_metrics(self):
        self._sample(self.horizon)
        T = self.horizon
        return {
            'n_requests': self.n_req,
            'n_accepted': self.n_acc,
            'acceptance_ratio': self.n_acc / self.n_req if self.n_req else 0.0,
            'utilization': (self.int_cpu + self.int_mem) / (2 * T),
            'util_cpu': self.int_cpu / T,
            'util_mem': self.int_mem / T,
            'fragmentation': self.int_frag / T,
            'energy_kw_tu': self.int_pow / 1000.0,
            'mean_power_w': self.int_pow / T,
            'mean_active_nodes': self.int_active / T,
            'mean_latency_ms': float(np.mean(self.latencies))
                               if self.latencies else 0.0,
            'sla_violation_rate': self.sla_viol / self.n_acc
                                  if self.n_acc else 0.0,
            'ep_return': self.ep_return,
            'ep_steps': self.ep_steps,
            'rej_pos': {str(k): v for k, v in
                        sorted(self.rej_pos.items())},
            'acc_by_len': {str(k): v for k, v in
                           sorted(self.acc_by_len.items())},
        }
