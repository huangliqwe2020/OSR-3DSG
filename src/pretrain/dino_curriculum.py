"""Select increasingly difficult DINO pairs without changing graph masking."""
import math

import torch


def select_visible_edges(edges, node_visible1, node_visible2,
                         edge_visible1, edge_visible2,
                         minimum_visible_endpoints=1):
    """Fixed DINO eligibility: admit every legal pair, without a schedule."""
    selected, stats = select_curriculum_edges(
        edges, node_visible1, node_visible2, edge_visible1, edge_visible2,
        hard_fraction=1., minimum_visible_endpoints=minimum_visible_endpoints)
    stats.pop('dino_edge_curriculum_hard_fraction')
    return selected, stats


def select_curriculum_edges(edges, node_visible1, node_visible2,
                            edge_visible1, edge_visible2, hard_fraction,
                            minimum_visible_endpoints=0):
    """Keep easy pairs; admit a fraction of hard reverse/parallel edge groups.

    Both views must expose the edge itself. Easy pairs expose both endpoints
    in both views. The optional endpoint floor applies throughout the course,
    including its final phase. An endpoint counts only if visible in BOTH
    views. Zero preserves previous experiments; one forbids double-hidden pairs.
    Selection uses topology and masks, never GT or teacher logits.
    """
    fraction = float(hard_fraction)
    if not math.isfinite(fraction) or not 0. <= fraction <= 1.:
        raise ValueError('DINO hard-edge fraction must be finite and in [0,1]')
    if isinstance(minimum_visible_endpoints, bool) or minimum_visible_endpoints not in (0, 1, 2):
        raise ValueError('minimum_visible_endpoints must be 0, 1 or 2')
    common = edge_visible1 & edge_visible2
    endpoints = node_visible1 & node_visible2
    count_visible = endpoints[edges[0]].long() + endpoints[edges[1]].long()
    eligible = common & (count_visible >= minimum_visible_endpoints)
    easy = common & endpoints[edges[0]] & endpoints[edges[1]]
    hard = eligible & ~easy
    selected = easy.clone()
    if fraction == 1.:
        selected = eligible.clone()
    elif fraction > 0. and hard.any():
        ids = torch.where(hard)[0]
        src, dst = edges[:, ids]
        keys = torch.minimum(src, dst) * node_visible1.numel() + torch.maximum(src, dst)
        groups, inverse = torch.unique(keys, return_inverse=True)
        count = int(round(fraction * groups.numel()))
        if count:
            chosen = torch.randperm(groups.numel(), device=edges.device)[:count]
            include = torch.zeros(groups.numel(), dtype=torch.bool, device=edges.device)
            include[chosen] = True
            selected[ids] = include[inverse]
    selected_hard = selected & hard
    stats = dict(
        dino_edge_curriculum_hard_fraction=edges.new_tensor(fraction, dtype=torch.float32),
        dino_edge_common_visible_pairs=common.sum().float(),
        dino_edge_endpoint_excluded_pairs=(common & ~eligible).sum().float(),
        dino_edge_eligible_pairs=eligible.sum().float(),
        dino_edge_easy_pairs=easy.sum().float(),
        dino_edge_hard_candidate_pairs=hard.sum().float(),
        dino_edge_hard_selected_pairs=selected_hard.sum().float(),
        dino_edge_selected_pairs=selected.sum().float(),
        dino_edge_hard_realized_fraction=selected_hard.sum().float() / hard.sum().clamp_min(1),
    )
    return selected, stats
