"""Conservative, geometry-only direction targets in a declared XY frame.

An overlapping axis is UNKNOWN, not a negative label. Independent axes allow
right+front. No annotations or model outputs enter target construction.
"""
import math

import torch
import torch.nn.functional as F

DIRECTION_NAMES = ('right', 'left', 'front', 'behind')


@torch.no_grad()
def bbox_direction_targets(points, descriptor, edges, point_offsets=None,
                           source_relative_to_target=False,
                           semantic_axis_signs=(1., 1.),
                           margin_m=.02, relative_margin=.05,
                           confidence_scale=.25, min_distance=1e-3):
    """Build [E,4] targets/weights from COMPLETE teacher points [N,C,P].

    A positive direction requires the two sampled AABB projections to be
    separated by ``margin_m + relative_margin * mean_object_extent``.
    The opposite direction alone is a confident negative. All overlapping
    or near-contact axes receive weight zero for BOTH signs. Confidence
    increases continuously with separation beyond this uncertainty band.

    This is a conservative physical relation, not a reproduction of 3DSSG's
    unpublished full annotation formula. Public reference positions restore
    centered points. Crop offsets, when present, restore their world frame.
    """
    if points.ndim != 3 or points.shape[1] < 2 or points.shape[2] < 2:
        raise ValueError('Direction targets require [N,C,P] teacher points, C>=2, P>=2')
    if descriptor.ndim != 2 or descriptor.shape[0] != points.shape[0] or descriptor.shape[1] < 2:
        raise ValueError('Teacher descriptors must match points and contain XY centers')
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError('Edges must have shape [2,E]')
    settings = (margin_m, relative_margin, confidence_scale, min_distance)
    if any(not math.isfinite(float(x)) or x < 0 for x in settings) or confidence_scale == 0 or min_distance == 0:
        raise ValueError('Direction margins must be finite/nonnegative; scale and min_distance positive')
    signs = points.new_tensor(semantic_axis_signs)
    if signs.shape != (2,) or not bool(((signs == 1) | (signs == -1)).all()):
        raise ValueError('Direction axis signs must contain two values in {-1,+1}')
    if not bool(torch.isfinite(points[:, :2]).all() & torch.isfinite(descriptor[:, :2]).all()):
        raise ValueError('Direction target geometry must be finite')
    world = points[:, :2].float() + descriptor[:, :2, None].float()
    if point_offsets is not None:
        if point_offsets.ndim != 2 or point_offsets.shape[0] != len(points) or point_offsets.shape[1] < 2:
            raise ValueError('Point offsets must have shape [N,C], C>=2')
        if not bool(torch.isfinite(point_offsets[:, :2]).all()):
            raise ValueError('Point offsets must be finite')
        world = world + point_offsets[:, :2, None].float()
    lower, upper = world.amin(-1), world.amax(-1)
    center = world.mean(-1)
    src, dst = edges[0].long(), edges[1].long()
    if source_relative_to_target:
        src, dst = dst, src
    delta = center[dst] - center[src]
    distance = delta.norm(dim=-1)
    unit = delta / distance.clamp_min(min_distance)[:, None]
    vector_valid = distance > min_distance

    # Delta-method sampling uncertainty of the two object centers. This is
    # only a sampling-noise estimate, not a guarantee against scan occlusion.
    sem = world.std(-1, unbiased=False) / math.sqrt(points.shape[-1])
    axis_noise = (sem[src].square() + sem[dst].square()).sqrt()
    # AABB overlap makes a categorical separation unknown, but a center
    # displacement component can still be reliable. Keep its continuous
    # target, downweighting signs close to sampling/physical uncertainty.
    axis_weight = (delta.abs() / (
        3 * axis_noise + margin_m + min_distance)).clamp(0, 1)
    axis_weight = axis_weight * vector_valid[:, None]
    center_noise = (sem[src].square() + sem[dst].square()).sum(-1).sqrt()
    vector_weight = ((distance - min_distance) / (
        3 * center_noise + margin_m + min_distance)).clamp(0, 1)
    vector_weight = vector_weight * vector_valid

    positive_gap = lower[dst] - upper[src]
    negative_gap = lower[src] - upper[dst]
    forward_gap = torch.where(signs[None] > 0, positive_gap, negative_gap)
    backward_gap = torch.where(signs[None] > 0, negative_gap, positive_gap)
    extent = .5 * ((upper - lower)[src] + (upper - lower)[dst])
    margin = margin_m + relative_margin * extent
    direction = torch.stack((forward_gap, backward_gap), dim=-1)  # [E,axis,sign]
    positive = direction > margin[..., None]
    # Both opposite entries are supervised only when one direction is clear.
    axis_confidence = ((direction.amax(-1) - margin) / (
        confidence_scale * extent + margin_m + min_distance)).clamp(0, 1)
    axis_valid = positive.any(-1) & vector_valid[:, None]
    weights = (axis_confidence * axis_valid)[..., None].expand(-1, -1, 2)
    return {
        'unit': unit.detach(), 'vector_valid': vector_valid.detach(),
        'vector_weight': vector_weight.detach(),
        'axis_weight': axis_weight.detach(),
        'targets': positive.reshape(-1, 4).float().detach(),
        'weights': weights.reshape(-1, 4).detach(),
        'axis_valid': axis_valid.detach(),
        'gaps': direction.reshape(-1, 4).detach(),
        'axis_margin': margin.detach(),
    }


def confidence_binary_loss(logits, targets, weights):
    """Unknown target entries contribute exactly zero, including gradients."""
    if logits.shape != targets.shape or weights.shape != logits.shape:
        raise ValueError('Direction logits, targets and weights must have equal shape')
    terms = F.binary_cross_entropy_with_logits(
        logits, targets.detach().to(logits), reduction='none')
    weight = weights.detach().to(logits)
    return (terms * weight).sum() / weight.sum().clamp_min(1e-8)


def confidence_vector_loss(prediction, unit, weights):
    terms = 1 - (prediction * unit.detach().to(prediction)).sum(-1)
    weight = weights.detach().to(prediction)
    return (terms * weight).sum() / weight.sum().clamp_min(1e-8)


def axis_balanced_binary_loss(logits, targets, weights):
    """Normalize each XY axis separately, then average axes with evidence."""
    if logits.shape != targets.shape or weights.shape != logits.shape:
        raise ValueError('Direction logits, targets and weights must have equal shape')
    terms = F.binary_cross_entropy_with_logits(
        logits, targets.detach().to(logits), reduction='none').reshape(-1, 2, 2)
    weight = weights.detach().to(logits).reshape(-1, 2, 2)
    mass = weight.sum((0, 2))
    per_axis = (terms * weight).sum((0, 2)) / mass.clamp_min(1e-8)
    return per_axis.sum() / (mass > 0).sum().clamp_min(1)


def raw_axis_coordinate_loss(blocks, unit, weights):
    """Supervise every transferable channel in [E,2,K], without an MLP.

    Coordinates retain physical XY unit-vector meaning. The independent
    per-axis normalizers prevent differing coverage from suppressing Y.
    Unknown AABB separation is never assigned a hard class here.
    """
    if blocks.ndim != 3 or blocks.shape[1] != 2 or blocks.shape[2] < 1:
        raise ValueError('Raw direction blocks must have shape [E,2,K], K>=1')
    if unit.shape != blocks.shape[:2] or weights.shape != unit.shape:
        raise ValueError('Direction coordinates/weights must have shape [E,2]')
    terms = F.smooth_l1_loss(blocks, unit.detach().to(blocks)[..., None].expand_as(blocks),
                             reduction='none', beta=.1).mean(-1)
    weight = weights.detach().to(blocks)
    mass = weight.sum(0)
    per_axis = (terms * weight).sum(0) / mass.clamp_min(1e-8)
    loss = per_axis.sum() / (mass > 0).sum().clamp_min(1)
    return loss, per_axis
