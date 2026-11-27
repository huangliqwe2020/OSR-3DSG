"""Detached monitors for local-branch scale, gate saturation and edge collapse."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def relation_health(relation, projected, valid=None):
    keys = ('local_norm_median', 'geometry_norm_median',
            'weighted_local_over_geometry_norm_median', 'gate_saturation_fraction',
            'raw_pairwise_cosine', 'projected_pairwise_cosine', 'nonfinite_fraction')
    zero = projected.new_zeros(())
    if valid is None:
        valid = torch.ones(len(projected), device=projected.device, dtype=torch.bool)
    if not valid.any():
        return dict.fromkeys(keys, zero)
    local = relation['r_local'][valid].float()
    geometry = relation['r_geo'][valid].float()
    gate = relation['gate'][valid].float()
    raw = relation['relation'][valid].float()
    x = projected[valid].float()
    def similarity(v):
        if len(v) < 2:
            return zero
        v = F.normalize(v, dim=-1)
        return (v.sum(0).square().sum() - len(v)) / (len(v) * (len(v) - 1))
    return dict(
        local_norm_median=local.norm(dim=-1).median(),
        geometry_norm_median=geometry.norm(dim=-1).median(),
        weighted_local_over_geometry_norm_median=((gate*local).norm(dim=-1)
            / geometry.norm(dim=-1).clamp_min(1e-8)).median(),
        gate_saturation_fraction=((gate < 1e-4) | (gate > 1-1e-4)).float().mean(),
        raw_pairwise_cosine=similarity(raw),
        projected_pairwise_cosine=similarity(x),
        nonfinite_fraction=torch.cat([v.flatten() for v in (local, geometry, gate, raw, x)]).isfinite().logical_not().float().mean())
