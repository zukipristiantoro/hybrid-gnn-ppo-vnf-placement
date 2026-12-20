"""Pure-Python NFVI simulator for Phase 1.

Implements the environment described in the paper, Sec. 2.2-2.3:
- substrate graph: nodes carry CPU/memory capacity, edges carry residual
  bandwidth and latency (Sec. 2.3 state definition);
- requests arrive as a Poisson process; chain length, per-VNF demands and
  SLA thresholds drawn from bounded uniform distributions (Sec. 2.2);
- an accepted SFC holds its resources for an exponentially distributed
  holding time, then releases them (assumption added in Phase 1: the paper
  does not state a holding-time model; without releases the substrate
  would fill up and the acceptance ratio would trivially go to zero).

This is a Python re-implementation of the described environment.
NS-3 and OpenStack are NOT used anywhere in this pipeline.
"""
import math
import heapq
import networkx as nx
import numpy as np


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


class Substrate:
    """Residual-resource view of one topology."""

    def __init__(self, graph, cfg, seed):
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        self.graph = nx.Graph()
        self.graph.add_nodes_from(graph.nodes())
        cpu_lo, cpu_hi = cfg['substrate']['node_cpu']
        mem_lo, mem_hi = cfg['substrate']['node_mem']
        self.cpu_cap = {}
        self.mem_cap = {}
        for n in graph.nodes():
            self.cpu_cap[n] = float(rng.uniform(cpu_lo, cpu_hi))
            self.mem_cap[n] = float(rng.uniform(mem_lo, mem_hi))
        self.cpu_res = dict(self.cpu_cap)
        self.mem_res = dict(self.mem_cap)
        bw_lo, bw_hi = cfg['substrate']['link_bw_fallback_mbps']
        lat_lo, lat_hi = cfg['substrate']['link_latency_fallback_ms']
        prop = cfg['substrate']['prop_speed_km_per_s']
        hop = cfg['substrate']['per_hop_ms']
        for u, v, d in graph.edges(data=True):
            raw = d.get('LinkSpeedRaw')
            if raw is not None:
                bw = float(raw) / 1e6  # bit/s -> Mbit/s
            else:
                bw = float(rng.uniform(bw_lo, bw_hi))
            lat = None
            try:
                la1, lo1 = float(graph.nodes[u]['Latitude']), float(graph.nodes[u]['Longitude'])
                la2, lo2 = float(graph.nodes[v]['Latitude']), float(graph.nodes[v]['Longitude'])
                lat = haversine_km(la1, lo1, la2, lo2) / prop * 1000.0 + hop
            except (KeyError, TypeError, ValueError):
                lat = float(rng.uniform(lat_lo, lat_hi))
            self.graph.add_edge(u, v, bw_cap=bw, bw_res=bw, latency=lat)
        self.total_cpu = sum(self.cpu_cap.values())
        self.total_mem = sum(self.mem_cap.values())
        self.n_nodes = self.graph.number_of_nodes()

    def node_free(self, n, cpu, mem):
        return self.cpu_res[n] >= cpu and self.mem_res[n] >= mem

    def alloc_node(self, n, cpu, mem):
        self.cpu_res[n] -= cpu
        self.mem_res[n] -= mem

    def free_node(self, n, cpu, mem):
        self.cpu_res[n] += cpu
        self.mem_res[n] += mem

    def alloc_link(self, u, v, bw):
        self.graph[u][v]['bw_res'] -= bw

    def free_link(self, u, v, bw):
        self.graph[u][v]['bw_res'] += bw

    def shortest_path(self, src, dst, min_bw):
        """Latency-shortest path using only links with residual BW >= min_bw.
        Returns (node list, total latency) or (None, inf) if infeasible."""
        usable = [(u, v) for u, v, d in self.graph.edges(data=True)
                  if d['bw_res'] >= min_bw]
        sub = self.graph.edge_subgraph(usable)
        try:
            path = nx.shortest_path(sub, src, dst, weight='latency')
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None, float('inf')
        lat = sum(self.graph[path[i]][path[i + 1]]['latency']
                  for i in range(len(path) - 1))
        return path, lat

    def utilisation(self):
        used_cpu = self.total_cpu - sum(self.cpu_res.values())
        used_mem = self.total_mem - sum(self.mem_res.values())
        return used_cpu / self.total_cpu, used_mem / self.total_mem

    def fragmentation(self):
        """Normalised Herfindahl index of free capacity, averaged over CPU
        and memory. 0 = all free capacity on one node (unfragmented),
        1 = perfectly evenly scattered. Computed on residual capacities."""
        def norm_hhi(free):
            tot = sum(free)
            if tot <= 0:
                return 0.0
            h = sum((f / tot) ** 2 for f in free)
            n = len(free)
            if n <= 1:
                return 0.0
            return (1.0 - h) / (1.0 - 1.0 / n)
        fc = norm_hhi(list(self.cpu_res.values()))
        fm = norm_hhi(list(self.mem_res.values()))
        return (fc + fm) / 2.0

    def power_w(self):
        """Instantaneous total power (W) under the linear model in config."""
        cfg = self.cfg['energy']
        total = 0.0
        for n in self.graph.nodes():
            used = self.cpu_cap[n] - self.cpu_res[n]
            if used <= 0:
                continue
            u = used / self.cpu_cap[n]
            total += cfg['p_idle_w'] + (cfg['p_max_w'] - cfg['p_idle_w']) * u
        return total

    def active_nodes(self):
        return sum(1 for n in self.graph.nodes()
                   if self.cpu_res[n] < self.cpu_cap[n])


class Request:
    def __init__(self, rid, arrival, chain_len, vnf_cpu, vnf_mem, vlink_bw,
                 sla_ms, ingress, egress, holding):
        self.rid = rid
        self.arrival = arrival
        self.chain_len = chain_len
        self.vnf_cpu = vnf_cpu      # list per VNF
        self.vnf_mem = vnf_mem      # list per VNF
        self.vlink_bw = vlink_bw    # list per virtual link (len = chain_len+1 incl. ingress/egress legs)
        self.sla_ms = sla_ms
        self.ingress = ingress
        self.egress = egress
        self.holding = holding


def generate_requests(substrate, cfg, n_target, seed):
    """Poisson arrivals over the horizon; bounded-uniform request fields."""
    rng = np.random.default_rng(seed)
    sim = cfg['simulation']
    req_cfg = cfg['requests']
    nodes = list(substrate.graph.nodes())
    horizon = sim['horizon']
    lam = sim['arrival_rate']
    t = 0.0
    reqs = []
    rid = 0
    while True:
        t += rng.exponential(1.0 / lam)
        if t > horizon or len(reqs) >= n_target:
            break
        clen = int(rng.integers(req_cfg['chain_length'][0],
                                req_cfg['chain_length'][1] + 1))
        vnf_cpu = [float(rng.uniform(*req_cfg['vnf_cpu'])) for _ in range(clen)]
        vnf_mem = [float(rng.uniform(*req_cfg['vnf_mem'])) for _ in range(clen)]
        vlink_bw = [float(rng.uniform(*req_cfg['vlink_bw_mbps']))
                    for _ in range(clen + 1)]
        sla = float(rng.uniform(*req_cfg['sla_latency_ms']))
        ingress, egress = rng.choice(nodes, size=2, replace=False)
        holding = float(rng.exponential(sim['holding_mean']))
        reqs.append(Request(rid, t, clen, vnf_cpu, vnf_mem, vlink_bw,
                            sla, ingress, egress, holding))
        rid += 1
    return reqs


class Placement:
    """A committed allocation, for release at departure."""
    def __init__(self, req, nodes, paths):
        self.req = req
        self.nodes = nodes            # physical node per VNF (chain order)
        self.paths = paths            # list of (path, bw) incl. ingress/egress legs
        self.depart = req.arrival + req.holding
        self.latency = None


def run_simulation(substrate, requests, place_fn, cfg):
    """Discrete-event run. place_fn(substrate, req) -> Placement | None.
    Returns per-run aggregates and time-weighted samples."""
    events = []  # (time, kind, counter, payload) — counter breaks ties
    counter = [0]

    def push_event(t, kind, payload):
        counter[0] += 1
        heapq.heappush(events, (t, kind, counter[0], payload))

    for r in requests:
        push_event(r.arrival, 0, r)
    active = []  # heap of (depart, placement)
    n_req = 0
    n_acc = 0
    latencies = []
    sla_viol = 0
    # time-weighted integrators
    last_t = 0.0
    int_cpu = int_mem = int_frag = int_pow = 0.0
    int_active = 0.0
    horizon = cfg['simulation']['horizon']

    def sample(t):
        nonlocal last_t, int_cpu, int_mem, int_frag, int_pow, int_active
        dt = t - last_t
        if dt > 0:
            uc, um = substrate.utilisation()
            int_cpu += uc * dt
            int_mem += um * dt
            int_frag += substrate.fragmentation() * dt
            int_pow += substrate.power_w() * dt
            int_active += substrate.active_nodes() * dt
            last_t = t

    while events:
        t, kind, _, payload = heapq.heappop(events)
        if t > horizon:
            break
        sample(t)
        if kind == 0:  # arrival
            req = payload
            n_req += 1
            pl = place_fn(substrate, req)
            if pl is not None:
                n_acc += 1
                latencies.append(pl.latency)
                if pl.latency > req.sla_ms:
                    sla_viol += 1
                heapq.heappush(active, (pl.depart, 1, pl))
                push_event(pl.depart, 1, pl)
        else:  # departure
            pl = payload
            req = pl.req
            for i, node in enumerate(pl.nodes):
                substrate.free_node(node, req.vnf_cpu[i], req.vnf_mem[i])
            for path, bw in pl.paths:
                for a, b in zip(path[:-1], path[1:]):
                    substrate.free_link(a, b, bw)
    sample(horizon)
    T = horizon
    return {
        'n_requests': n_req,
        'n_accepted': n_acc,
        'acceptance_ratio': n_acc / n_req if n_req else 0.0,
        'util_cpu': int_cpu / T,
        'util_mem': int_mem / T,
        'utilization': (int_cpu + int_mem) / (2 * T),
        'fragmentation': int_frag / T,
        'energy_kw_tu': int_pow / 1000.0,  # total energy, kW x time-units
        'mean_power_w': int_pow / T,
        'mean_active_nodes': int_active / T,
        'mean_latency_ms': float(np.mean(latencies)) if latencies else 0.0,
        'sla_violation_rate': sla_viol / n_acc if n_acc else 0.0,
    }
