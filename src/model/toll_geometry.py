"""ToLL's 11-D object statistics and directed global relation descriptor."""
import torch


def preprocess_object_descriptor(descriptor, eps=1e-6, center=True, batch_ids=None):
    if descriptor.ndim != 2 or descriptor.shape[1] != 11:
        raise ValueError('ToLL alignment requires an [objects,11] descriptor')
    result = descriptor.clone()
    if center and len(result):
        if batch_ids is None:
            result[:, :3] = result[:, :3] - result[:, :3].mean(0, keepdim=True)
        else:
            ids = batch_ids.reshape(-1).long()
            if len(ids) != len(result):
                raise ValueError('One scene ID is required per object descriptor')
            _, inverse = ids.unique(sorted=True, return_inverse=True)
            sums = result.new_zeros(int(inverse.max()) + 1, 3)
            sums.index_add_(0, inverse, result[:, :3])
            means = sums / torch.bincount(inverse)[:, None].to(result.dtype)
            result[:, :3] = result[:, :3] - means[inverse]
    result[:, 6:] = result[:, 6:].clamp_min(eps)
    return result


def object_spatial_features(descriptor, eps=1e-6):
    """centroid3 + std3 + log(extent3) + log(volume) + log(length)."""
    result = descriptor.clone()
    if result.ndim != 2 or result.shape[1] != 11:
        raise ValueError('ToLL object features must have exactly 11 dimensions')
    result[:, 6:] = result[:, 6:].clamp_min(eps).log()
    return result


def pair_geometry11(descriptor, edge_index, eps=1e-6):
    """ToLL Gen_edge_descriptor: destination minus source, directed [i,j].

    delta(center)3, delta(std)3, log(extent ratio)3,
    log(volume ratio)1, log(length ratio)1. No anchor resampling statistics.
    """
    if descriptor.ndim != 2 or descriptor.shape[1] != 11:
        raise ValueError('11-D relation geometry requires [objects,11] statistics')
    source, target = edge_index
    a, b = descriptor[source], descriptor[target]
    epsilon = max(float(eps), torch.finfo(descriptor.dtype).eps)
    return torch.cat((b[:, :6] - a[:, :6],
                      torch.log(b[:, 6:].clamp_min(epsilon) /
                                a[:, 6:].clamp_min(epsilon))), dim=-1)
