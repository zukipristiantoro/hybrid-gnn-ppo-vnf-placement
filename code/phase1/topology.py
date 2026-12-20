"""Loaders for real public datasets used in Phase 1.

Sources (all public, downloaded 2026-12-10):
- Internet Topology Zoo (Knight et al. 2011), long-term mirror:
  https://github.com/mroughan/InternetTopologyZoo (gml/ directory).
  topology-zoo.org itself returns an empty reply from this VM, so the
  GitHub mirror (the project's own long-term store) was used.
- SNDLib (Orlowski et al.), current home https://sndlib.put.poznan.pl/
  (sndlib.zib.de only serves a meta-refresh page to curl).
  Files: download/sndlib-networks-native/geant.txt and abilene.txt.

No data is fabricated: capacities/latencies that the raw files do not
contain are assigned by explicit rules recorded in config.yaml.
"""
import re
import networkx as nx


def _dedup_parallel_edges(gml_text):
    """Drop duplicate undirected edge blocks (same node pair), keeping the
    first occurrence. Topology Zoo GML files may list parallel links
    (e.g. Cogentco has 245 edge blocks); a plain Graph cannot hold them.
    Handles both `edge` on its own line and `edge [` inline forms.
    """
    pattern = re.compile(r'(?m)^(\s*)edge\s*\[')
    # locate all edge-block starts and their matching close bracket
    spans = []
    for m in pattern.finditer(gml_text):
        start = m.start()
        # find the '[' that opens the block
        bpos = gml_text.index('[', m.start())
        depth = 0
        j = bpos
        while j < len(gml_text):
            ch = gml_text[j]
            if ch == '[':
                depth += 1
            elif ch == ']':
                depth -= 1
                if depth == 0:
                    break
            j += 1
        spans.append((start, j + 1))
    if not spans:
        return gml_text
    seen = set()
    out = []
    pos = 0
    for (s, e) in spans:
        block = gml_text[s:e]
        src = re.search(r'(?m)^\s*source\s+(\S+)', block)
        tgt = re.search(r'(?m)^\s*target\s+(\S+)', block)
        key = tuple(sorted((src.group(1), tgt.group(1)))) \
            if src and tgt else None
        out.append(gml_text[pos:s])
        if key is None or key not in seen:
            if key is not None:
                seen.add(key)
            out.append(block)
        pos = e
    out.append(gml_text[pos:])
    return ''.join(out)


def load_zoo_gml(path):
    """Load an Internet Topology Zoo GML file into an undirected nx.Graph.

    Nodes are keyed by their 'id' attribute; latitude/longitude/country
    attributes are preserved. Parallel edges are merged (first kept).
    """
    text = open(path, encoding='utf-8', errors='replace').read()
    text = _dedup_parallel_edges(text)
    g = nx.parse_gml(text, label='id')
    if g.is_directed():
        g = g.to_undirected()
    return g


def parse_sndlib_native(path):
    """Parse an SNDLib native-format network file.

    Returns dict with:
      nodes: list of node names
      links: list of dicts {name, u, v, pre_cap, pre_cost, ...}
      demands: list of dicts {name, src, dst, value, ...}
      meta: dict of META attributes
    """
    text = open(path, encoding='utf-8', errors='replace').read()
    # strip comment lines starting with '#'
    lines = [ln for ln in text.splitlines()
             if not ln.strip().startswith('#') and ln.strip()]
    s = '\n'.join(lines)

    def section(name):
        """Return the lines between `NAME (` and the matching `)` line."""
        out = []
        inside = False
        for ln in lines:
            s = ln.strip()
            if not inside:
                if re.match(r'^' + name + r'\s*\($', s):
                    inside = True
                continue
            if s == ')':
                break
            out.append(ln)
        return out

    meta = {}
    m = re.search(r'META\s*\((.*?)\)', s, re.S)
    if m:
        for line in m.group(1).splitlines():
            mm = re.match(r'\s*(\w+)\s*=\s*(.*)', line)
            if mm:
                meta[mm.group(1)] = mm.group(2).strip()

    nodes = []
    for line in section('NODES'):
        parts = line.split()
        if parts:
            nodes.append(parts[0])

    links = []
    for line in section('LINKS'):
        parts = line.split()
        if len(parts) >= 3:
            # name (u v) pre_cap pre_cost ... (cap cost)
            m2 = re.match(r'\s*(\S+)\s*\(\s*(\S+)\s+(\S+)\s*\)\s*(\S+)?', line)
            if m2:
                links.append({'name': m2.group(1), 'u': m2.group(2),
                              'v': m2.group(3),
                              'pre_cap': float(m2.group(4)) if m2.group(4) else None})

    demands = []
    for line in section('DEMANDS'):
        m2 = re.match(r'\s*(\S+)\s*\(\s*(\S+)\s+(\S+)\s*\)\s*\S*\s+(\S+)', line)
        if m2:
            try:
                demands.append({'name': m2.group(1), 'src': m2.group(2),
                                'dst': m2.group(3),
                                'value': float(m2.group(4))})
            except ValueError:
                pass
    return {'nodes': nodes, 'links': links, 'demands': demands, 'meta': meta}
