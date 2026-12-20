"""Phase 2 metrics and substrate variant.

New fragmentation (Phase 1 caveat a): the Phase 1 normalised-Herfindahl
definition saturated at 0.94-1.00 because free capacity is nearly evenly
spread at low utilisation. The operational definition below measures the
fraction of FREE capacity that is unusable for future placements:

  frag_cpu = sum(free_cpu_i for nodes with free_cpu_i < cpu_thresh)
             / total_free_cpu
  frag_mem = same with mem_thresh
  fragmentation = (frag_cpu + frag_mem) / 2

Thresholds = mean VNF demands (CPU 5.0, memory 10.0; see config.yaml).
At low load almost every node can host an average VNF, so frag ~ 0; as
load grows, more nodes are left with sub-threshold remainders and frag
rises. Edge cases: total_free <= 0 -> 0.0 (nothing free to be unusable).

Substrate2 subclasses the Phase 1 Substrate and overrides only
fragmentation(); everything else (capacities, latencies, power model,
routing) is inherited unchanged. Phase 1 files are NOT modified.
"""
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, '..', 'phase1'))

from code.simulator import Substrate  # noqa: E402


def operational_fragmentation(free_list, total_free, threshold):
    if total_free <= 0:
        return 0.0
    unusable = sum(f for f in free_list if f < threshold)
    return unusable / total_free


class Substrate2(Substrate):
    def __init__(self, graph, cfg, seed, frag_cfg=None):
        super().__init__(graph, cfg, seed)
        self.frag_cfg = frag_cfg or {'cpu_threshold': 5.0,
                                     'mem_threshold': 10.0}

    def fragmentation(self):
        fc = operational_fragmentation(
            list(self.cpu_res.values()), sum(self.cpu_res.values()),
            self.frag_cfg['cpu_threshold'])
        fm = operational_fragmentation(
            list(self.mem_res.values()), sum(self.mem_res.values()),
            self.frag_cfg['mem_threshold'])
        return (fc + fm) / 2.0

    def fragmentation_old(self):
        """Phase 1 normalised-HHI definition, for comparison."""
        return super().fragmentation()
