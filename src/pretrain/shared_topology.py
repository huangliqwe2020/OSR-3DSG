"""Sample one shared graph before student-only attribute masking."""
from collections import defaultdict
import torch


def shared_topology_indices(edges, batch_ids, probability=.5,
                            node_drop_range=(.1, .2), edge_drop_range=(.1, .3),
                            min_nodes=6, min_degree=2):
    """Return retained old node/edge IDs and remapped edges, without labels.

    A spanning forest is protected during paired edge removal. Student and
    teacher must consume these exact same indices. Input tensors are untouched.
    """
    groups = batch_ids[:, 0].detach().cpu().tolist()
    pairs = edges.detach().cpu().T.tolist()
    scene_nodes = defaultdict(list)
    for i, group in enumerate(groups):
        scene_nodes[group].append(i)
    retained = set(range(len(groups)))
    drop_by_scene = {}
    for group, indices in scene_nodes.items():
        if torch.rand(()).item() >= probability:
            continue
        ratio = torch.empty(()).uniform_(*node_drop_range).item()
        count = min(round(len(indices) * ratio), max(len(indices) - min_nodes, 0))
        order = torch.randperm(len(indices)).tolist()
        retained.difference_update(indices[j] for j in order[:count])
        drop_by_scene[group] = torch.empty(()).uniform_(*edge_drop_range).item()
    alive_edges = [i for i, (s, d) in enumerate(pairs) if s in retained and d in retained]
    undirected = defaultdict(lambda: defaultdict(list))
    for i in alive_edges:
        s, d = pairs[i]
        undirected[groups[s]][tuple(sorted((s, d)))].append(i)
    removed_edges = set()
    for group, ratio in drop_by_scene.items():
        edge_groups = undirected[group]
        keys = list(edge_groups)
        if not keys:
            continue
        keys = [keys[i] for i in torch.randperm(len(keys)).tolist()]
        parent = {v: v for v in scene_nodes[group] if v in retained}
        degree = defaultdict(int)
        for s, d in keys:
            degree[s] += 1
            degree[d] += 1
        def find(v):
            while parent[v] != v:
                parent[v] = parent[parent[v]]
                v = parent[v]
            return v
        protected = set()
        for s, d in keys:
            a, b = find(s), find(d)
            if a != b:
                parent[a] = b
                protected.add((s, d))
        budget = round(len(keys) * ratio)
        removed = 0
        for s, d in keys:
            if removed >= budget:
                break
            if (s, d) in protected or min(degree[s], degree[d]) <= min_degree:
                continue
            removed_edges.update(edge_groups[(s, d)])
            degree[s] -= 1
            degree[d] -= 1
            removed += 1
    nodes = torch.tensor(sorted(retained), dtype=torch.long, device=edges.device)
    edge_ids = torch.tensor([i for i in alive_edges if i not in removed_edges],
                            dtype=torch.long, device=edges.device)
    mapping = torch.full((len(groups),), -1, dtype=torch.long, device=edges.device)
    mapping[nodes] = torch.arange(len(nodes), device=edges.device)
    remapped = mapping[edges[:, edge_ids]]
    if remapped.numel() and (remapped < 0).any():
        raise RuntimeError('Shared topology contains a deleted endpoint')
    return nodes, edge_ids, remapped
