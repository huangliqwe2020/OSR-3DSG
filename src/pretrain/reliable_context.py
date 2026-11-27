"""Label-free token masking with directed, distinct visible context support."""
from collections import defaultdict
import math

import torch


def context_support(edges, node_mask, edge_mask, receiver_row=0):
    """Count visible neighbors reached through visible edges, and edge endpoints.

    MMG's target_to_source flow receives messages at edge_index[0]. Parallel
    edges and self-loops must not manufacture a second independent neighbor.
    """
    receiver, sender = edges[receiver_row], edges[1 - receiver_row]
    valid = ~edge_mask & ~node_mask[sender] & (receiver != sender)
    n = node_mask.numel()
    keys = torch.unique(receiver[valid] * n + sender[valid])
    counts = torch.bincount(keys // max(n, 1), minlength=n)
    endpoint_counts = (~node_mask[edges[0]]).long() + (~node_mask[edges[1]]).long()
    endpoint_counts = endpoint_counts - ((edges[0] == edges[1]) & ~node_mask[edges[0]]).long()
    return counts, endpoint_counts


def sample_reliable_masks(edges, batch_ids, node_ratios, edge_ratios,
                          min_visible_nodes=3, min_neighbors=2, receiver_row=0):
    """Ratios are budgets; infeasible queries stay visible, without adding edges.

    One small batched transfer to CPU, followed by set operations per scene.
    A masked node has >=k DISTINCT visible message senders through unmasked
    edges. A masked edge has two visible endpoints. Additionally preserve up
    to k visible neighbors of every endpoint when hiding edge groups. Reverse
    directions are masked together. Neither labels nor point features are used.
    """
    if min_neighbors < 2 or min_visible_nodes < 2 or receiver_row not in (0, 1):
        raise ValueError('Reliable masking requires >=2 visible contexts and a valid flow')
    groups = batch_ids.reshape(-1).detach().cpu().tolist()
    pairs = edges.detach().cpu().T.tolist()
    n = len(groups)
    scenes = defaultdict(list)
    for v, group in enumerate(groups):
        scenes[group].append(v)
    adjacency = [set() for _ in range(n)]
    edge_groups = defaultdict(dict)
    for i, (s, d) in enumerate(pairs):
        if groups[s] != groups[d]:
            raise ValueError('Cross-scene edges are not valid context')
        if s != d:
            adjacency[(s, d)[receiver_row]].add((s, d)[1 - receiver_row])
        edge_groups[groups[s]].setdefault(tuple(sorted((s, d))), []).append(i)
    scene_nodes = list(scenes.values())
    outputs = []
    for node_ratio, edge_ratio in zip(node_ratios, edge_ratios):
        hidden = set()
        capacities = [max(len(vs) - min_visible_nodes, 0) for vs in scene_nodes]
        counts = [min(math.floor(len(vs) * node_ratio), cap)
                  for vs, cap in zip(scene_nodes, capacities)]
        remaining = min(round(n * node_ratio), sum(capacities)) - sum(counts)
        while remaining > 0:
            candidates = [i for i in torch.randperm(len(scene_nodes)).tolist()
                          if counts[i] < capacities[i]]
            candidates.sort(key=lambda i: len(scene_nodes[i]) * node_ratio - counts[i], reverse=True)
            for i in candidates[:remaining]:
                counts[i] += 1
                remaining -= 1
        for vs, budget in zip(scene_nodes, counts):
            selected = set()
            for index in torch.randperm(len(vs)).tolist():
                if len(selected) >= budget:
                    break
                query = vs[index]
                proposed = selected | {query}
                if all(len(adjacency[q] - proposed) >= min_neighbors for q in proposed):
                    selected.add(query)
            hidden.update(selected)
        # Counts exclude masked senders, but include masked receivers.
        visible_degree = [len(neighbors - hidden) for neighbors in adjacency]
        required = [min(min_neighbors, degree) for degree in visible_degree]
        hidden_edges = set()
        for group, vs in scenes.items():
            candidates = list(edge_groups[group].items())
            budget = round(sum(len(ids) for _, ids in candidates) * edge_ratio)
            selected_count = 0
            for index in torch.randperm(len(candidates)).tolist():
                (s, d), ids = candidates[index]
                if selected_count >= budget:
                    break
                if s == d or s in hidden or d in hidden:
                    continue
                # Every parallel/reverse edge in the pair is hidden together.
                receivers = {(pairs[i][receiver_row], pairs[i][1-receiver_row]) for i in ids}
                if any(visible_degree[r] - 1 < required[r] for r, _ in receivers):
                    continue
                # Paired/parallel groups are indivisible; stay below the budget.
                if selected_count + len(ids) > budget:
                    continue
                hidden_edges.update(ids)
                selected_count += len(ids)
                for r, _ in receivers:
                    visible_degree[r] -= 1
        if any(visible_degree[q] < min_neighbors for q in hidden):
            raise RuntimeError('Masked node lacks reliable visible context')
        if any(pairs[i][0] in hidden or pairs[i][1] in hidden
               or pairs[i][0] == pairs[i][1] for i in hidden_edges):
            raise RuntimeError('Masked edge lacks two visible endpoints')
        nodes = torch.zeros(n, dtype=torch.bool, device=edges.device)
        masked_edges = torch.zeros(len(pairs), dtype=torch.bool, device=edges.device)
        if hidden:
            nodes[list(hidden)] = True
        if hidden_edges:
            masked_edges[list(hidden_edges)] = True
        outputs.append((nodes, masked_edges))
    return outputs[0][0], outputs[1][0], outputs[0][1], outputs[1][1]
