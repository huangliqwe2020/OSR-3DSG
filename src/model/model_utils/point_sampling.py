"""Resize point sets without introducing coordinates outside the input set."""
import torch


def resample_point_indices(indices, output_points):
    """Subsample without replacement, or retain every index and pad repeats."""
    if indices.ndim != 2 or indices.shape[1] == 0:
        raise ValueError('indices must be nonempty [B,P]')
    if (isinstance(output_points, bool) or int(output_points) != output_points
            or int(output_points) < 1):
        raise ValueError('output_points must be a positive integer')
    output_points = int(output_points)
    batch, count = indices.shape
    if output_points == count:
        return indices
    if output_points < count:
        chosen = torch.rand(batch, count, device=indices.device).argsort(-1)[:, :output_points]
        return indices.gather(1, chosen)
    extra = torch.randint(count, (batch, output_points - count), device=indices.device)
    return torch.cat((indices, indices.gather(1, extra)), 1)


def resample_points(points, output_points):
    """Resize [B,C,P] using the same sampled indices for every channel."""
    if output_points is None:
        return points
    if points.ndim != 3 or points.shape[2] == 0:
        raise ValueError('points must be nonempty [B,C,P]')
    indices = torch.arange(points.shape[2], device=points.device)[None].expand(points.shape[0], -1)
    chosen = resample_point_indices(indices, output_points)
    return points.gather(2, chosen[:, None].expand(-1, points.shape[1], -1))
