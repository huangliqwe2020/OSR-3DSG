"""PointNet with an explicit FPS-grouped input masking operation.

Mask once while constructing student views, before either the object or the
relation encoder sees them. Ordinary forward (including teacher/inference)
never masks points. No parameters are added to the legacy PointNet state.
"""
import math

import torch

from src.model.model_utils.network_PointNet import PointNetfeat
from src.model.model_utils.point_sampling import resample_point_indices


@torch.no_grad()
def fps_group_indices(xyz, num_groups):
    """FPS centers and disjoint nearest-center groups, using only PyTorch.

    xyz is [B,P,3]. Unlike overlapping KNN patches, each original point has
    exactly one group, so a hidden group cannot leak through a visible patch.
    """
    if xyz.ndim != 3 or xyz.shape[-1] != 3 or xyz.shape[1] == 0:
        raise ValueError('FPS grouping requires nonempty [B,P,3] coordinates')
    if int(num_groups) < 1:
        raise ValueError('num_groups must be >= 1')
    coordinates = xyz.detach().float()
    batch, points, _ = coordinates.shape
    groups = min(int(num_groups), points)
    rows = torch.arange(batch, device=xyz.device)
    indices = torch.empty(batch, groups, dtype=torch.long, device=xyz.device)
    selected = torch.zeros(batch, points, dtype=torch.bool, device=xyz.device)
    distance = torch.full((batch, points), float('inf'), device=xyz.device)
    # Choose an extreme point rather than depending on input index zero.
    farthest = (coordinates - coordinates.mean(1, keepdim=True)).square().sum(-1).argmax(-1)
    for group in range(groups):
        indices[:, group] = farthest
        selected[rows, farthest] = True
        center = coordinates[rows, farthest, None]
        distance = torch.minimum(distance, (coordinates - center).square().sum(-1))
        # Exclude selected INDICES even for coincident/degenerate geometry.
        farthest = distance.masked_fill(selected, -1.0).argmax(-1)
    centers = coordinates[rows[:, None], indices]
    squared_distance = (coordinates[:, None] - centers[:, :, None]).square().sum(-1)
    group_ids = squared_distance.argmin(1)
    # Coincident centers must still own their sampled point indices.
    group_ids.scatter_(1, indices, torch.arange(groups, device=xyz.device)[None].expand(batch, -1))
    return indices, group_ids, squared_distance


def fps_group_mask(points, mask_ratio=0.8, num_groups=32, output_points=None):
    """Keep a local block of FPS groups with an exact original-point budget.

    Whole groups nearest a randomly selected FPS center are kept first; the
    boundary group is trimmed to round(P * (1-mask_ratio)) points. Retained
    indices are then resized to output_points (default P), never replaced
    with zero or hidden coordinates. The mask budget always uses the ORIGINAL
    P, even when the encoder takes a different number of points.
    """
    if points.ndim != 3 or points.shape[1] < 3 or points.shape[2] == 0:
        raise ValueError('PointNet masking requires nonempty [B,C>=3,P] points')
    if not math.isfinite(float(mask_ratio)) or not 0.0 <= mask_ratio < 1.0:
        raise ValueError('mask_ratio must be finite and in [0,1)')
    batch, channels, count = points.shape
    visible_count = max(1, min(count, int(round(count * (1.0 - mask_ratio)))))
    with torch.no_grad():
        center_indices, group_ids, squared_distance = fps_group_indices(
            points[:, :3].transpose(1, 2), num_groups)
        groups = center_indices.shape[1]
        rows = torch.arange(batch, device=points.device)
        seed_group = torch.randint(groups, (batch,), device=points.device)
        # Order disjoint groups by distance from one local seed per object.
        seed_points = center_indices[rows, seed_group]
        center_distance = squared_distance[rows, :, seed_points]
        group_rank = center_distance.argsort(-1).argsort(-1)
        point_rank = group_rank.gather(1, group_ids).float()
        own_distance = squared_distance.gather(1, group_ids[:, None]).squeeze(1)
        within_group = own_distance / own_distance.amax(1, keepdim=True).clamp_min(1e-12)
        order = (point_rank + 0.5 * within_group).argsort(-1)
        visible_indices = order[:, :visible_count]
        if visible_count == count:
            visible_indices = torch.arange(count, device=points.device)[None].expand(batch, -1)
        sample_indices = resample_point_indices(
            visible_indices, count if output_points is None else output_points)
        visible_mask = torch.zeros(batch, count, dtype=torch.bool, device=points.device)
        visible_mask.scatter_(1, sample_indices, True)
        group_counts = torch.zeros(batch, groups, dtype=torch.long, device=points.device)
        group_counts.scatter_add_(1, group_ids, torch.ones_like(group_ids))
        retained_counts = torch.zeros_like(group_counts)
        retained_counts.scatter_add_(1, group_ids, visible_mask.long())
    masked = points.gather(2, sample_indices[:, None].expand(-1, channels, -1))
    return masked, {
        'center_indices': center_indices,
        'group_ids': group_ids,
        'seed_group': seed_group,
        'visible_indices': visible_indices,
        'sample_indices': sample_indices,
        'visible_mask': visible_mask,
        'visible_group_mask': retained_counts > 0,
        'fully_visible_group_mask': retained_counts == group_counts,
    }


class ScenePointNetEncoder(PointNetfeat):
    """Legacy PointNet weights/output plus a student-view masking interface."""
    def __init__(self, num_groups=32, **kwargs):
        super().__init__(**kwargs)
        if int(num_groups) < 1:
            raise ValueError('num_groups must be >= 1')
        self.num_groups = int(num_groups)

    def group_and_mask(self, points, mask_ratio=0.8, output_points=None):
        return fps_group_mask(points, mask_ratio, self.num_groups, output_points)
