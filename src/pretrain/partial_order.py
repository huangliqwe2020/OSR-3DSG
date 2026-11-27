"""Geometry-only partial order and bounded, full-feature direction readout."""
import math

import torch
from torch import nn
import torch.nn.functional as F


class CosineAxisDirection(nn.Module):
    """Two linear axes use all channels; scores have bounded cosine margins."""
    def __init__(self, in_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(2, in_dim))
        nn.init.normal_(self.weight, std=.02)

    def coordinates(self, features):
        return F.normalize(features, dim=-1) @ F.normalize(self.weight, dim=-1).T

    def forward(self, features):
        return F.normalize(self.coordinates(features), dim=-1)


@torch.no_grad()
def partial_order_targets(points, descriptor, edges, point_offsets=None,
                          source_relative_to_target=False,
                          semantic_axis_signs=(-1., 1.), margin_m=.02,
                          noise_multiplier=3.):
    """Known iff mean/bbox centers agree and mean displacement clears noise.

    No GT enters target construction. The SEM describes sampled-cloud noise,
    not unobserved occlusion or registration error. Unknown is never negative.
    """
    if (points.ndim != 3 or points.shape[1] < 2 or points.shape[2] < 2
            or descriptor.ndim != 2 or descriptor.shape[0] != len(points)
            or descriptor.shape[1] < 2 or edges.ndim != 2 or edges.shape[0] != 2):
        raise ValueError('Expected points[N,C>=2,P>=2], descriptors[N,D>=2], edges[2,E]')
    if any(not math.isfinite(float(v)) or v < 0 for v in (margin_m, noise_multiplier)):
        raise ValueError('Partial-order margins must be finite and nonnegative')
    signs = points.new_tensor(semantic_axis_signs)
    if signs.shape != (2,) or not bool(((signs == 1) | (signs == -1)).all()):
        raise ValueError('Expected two semantic axis signs in {-1,+1}')
    world = points[:, :2].float() + descriptor[:, :2, None].float()
    if point_offsets is not None:
        if point_offsets.ndim != 2 or point_offsets.shape[0] != len(points) or point_offsets.shape[1] < 2:
            raise ValueError('Point offsets must be [N,C>=2]')
        world = world + point_offsets[:, :2, None].float()
    if not bool(torch.isfinite(world).all()):
        raise ValueError('Nonfinite world points')
    src, dst = edges.long()
    if source_relative_to_target:
        src, dst = dst, src
    center = world.mean(-1)
    box = (world.amin(-1) + world.amax(-1)) * .5
    delta, box_delta = center[dst]-center[src], box[dst]-box[src]
    sem = world.std(-1, unbiased=False) / math.sqrt(points.shape[-1])
    threshold = float(margin_m) + float(noise_multiplier) * (
        sem[src].square() + sem[dst].square()).sqrt()
    known = ((delta.abs() > threshold)
             & (delta.sign() == box_delta.sign()))
    confidence = ((delta.abs()-threshold) / (
        delta.abs()+threshold).clamp_min(1e-8)).clamp(0, 1) * known
    signed = delta.sign()
    # Compatibility with independent-axis diagnostic names right,left,front,behind.
    classes = (delta * signs < 0).long()
    targets = F.one_hot(classes, 2).float() * known[..., None]
    return dict(axis_sign=signed, axis_valid=known, axis_weight=confidence,
                targets=targets.reshape(-1, 4),
                weights=confidence[..., None].expand(-1, -1, 2).reshape(-1, 4),
                unit=F.normalize(delta, dim=-1),
                vector_valid=torch.zeros(len(edges.T), dtype=torch.bool, device=points.device))


def partial_order_hinge(scores, targets, visible=None, margin=.1, weighted=True):
    """Axis-balanced means over BOTH views; reached margins have zero gradient."""
    if not math.isfinite(float(margin)) or not 0 < margin < 1:
        raise ValueError('Cosine margin must be in (0,1)')
    if scores.shape != targets['axis_sign'].shape or scores.shape[-1] != 2:
        raise ValueError('Scores and partial targets must be [E,2]')
    weight = (targets['axis_weight'] if weighted
              else targets['axis_valid'].float()).detach().to(scores)
    if visible is not None:
        weight = weight * visible[:, None]
    terms = F.relu(float(margin) - targets['axis_sign'].detach().to(scores) * scores)
    mass = weight.sum(0)
    per_axis = (terms * weight).sum(0) / mass.clamp_min(1e-8)
    return per_axis.sum() / (mass > 0).sum().clamp_min(1)


def partial_order_visible(edges, edge_mask=None, object_mask=None):
    keep = torch.ones(edges.shape[1], dtype=torch.bool, device=edges.device)
    if edge_mask is not None:
        keep &= ~edge_mask
    if object_mask is not None:
        keep &= ~(object_mask[edges[0]] | object_mask[edges[1]])
    return keep
