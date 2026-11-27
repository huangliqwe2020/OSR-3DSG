"""Training-only asymmetric minimal spectral anchoring."""
import math

import torch
from torch.nn import functional as F

from src.pretrain.precision import fp32_math


def validate_settings(rho, weight):
    if not 0.0 < rho < 1.0 or not math.isfinite(weight) or weight < 0.0:
        raise ValueError("AMSA requires 0 < rho < 1 and finite spectrum weight >= 0")


class GraphLayout:
    """Pack graph elements into padded rows, preserving their original order."""

    def __init__(self, groups, graph_count):
        self.groups = groups
        self.graph_count = graph_count
        counts = torch.bincount(groups, minlength=graph_count)
        self.width = max(1, int(counts.max()))
        order = groups.argsort(stable=True)
        starts = counts.cumsum(0) - counts
        self.local = torch.empty_like(groups)
        self.local[order] = torch.arange(len(groups), device=groups.device) - starts[groups[order]]
        self.present = self.pack(torch.ones_like(groups, dtype=torch.bool))

    def pack(self, values):
        result = values.new_zeros((self.graph_count, self.width, *values.shape[1:]))
        result[self.groups, self.local] = values
        return result

    def unpack(self, values):
        return values[self.groups, self.local]


class SpectralGraphs:
    """Geometric node graphs and shared-endpoint line graphs for one batch."""

    def __init__(self, batch_ids, edge_index):
        _, graph_ids = batch_ids.reshape(-1).unique(sorted=True, return_inverse=True)
        graph_count = int(graph_ids.max()) + 1
        self.nodes = GraphLayout(graph_ids, graph_count)
        self.edges = GraphLayout(graph_ids[edge_index[0]], graph_count)
        self.edge_index = edge_index
        local_src, local_dst = self.nodes.local[edge_index]
        self.local_src = local_src
        self.local_dst = local_dst
        src = self.edges.pack(local_src)
        dst = self.edges.pack(local_dst)
        self.line_adjacency = (
            (src[:, :, None] == src[:, None, :])
            | (src[:, :, None] == dst[:, None, :])
            | (dst[:, :, None] == src[:, None, :])
            | (dst[:, :, None] == dst[:, None, :])
        )

    @torch.no_grad()
    @fp32_math
    def weights(self, centers, object_visible=None, edge_visible=None):
        if object_visible is None:
            object_visible = self.nodes.present[self.nodes.groups, self.nodes.local]
        if edge_visible is None:
            edge_visible = self.edges.present[self.edges.groups, self.edges.local]
        src, dst = self.edge_index
        edge_visible = edge_visible & object_visible[src] & object_visible[dst]
        groups = self.edges.groups[edge_visible]
        left = self.local_src[edge_visible]
        right = self.local_dst[edge_visible]
        node_adjacency = torch.zeros(
            (self.nodes.graph_count, self.nodes.width, self.nodes.width),
            dtype=torch.bool, device=centers.device)
        node_adjacency[groups, left, right] = True
        node_adjacency[groups, right, left] = True
        node_valid = self.nodes.pack(object_visible)
        edge_valid = self.edges.pack(edge_visible)
        midpoints = (centers[src] + centers[dst]) * .5
        return (
            gaussian_weights(self.nodes.pack(centers), node_adjacency, node_valid),
            gaussian_weights(self.edges.pack(midpoints), self.line_adjacency, edge_valid),
        )


def gaussian_weights(positions, adjacency, visible):
    connected = adjacency & visible[:, :, None] & visible[:, None, :]
    connected = connected & ~torch.eye(positions.shape[1], dtype=torch.bool,
                                       device=positions.device)
    distance = (positions[:, :, None] - positions[:, None, :]).square().sum(-1)
    # Use the lower median as in torch.median. An empty graph has all-zero W.
    median = distance.masked_fill(~connected, float("nan")).flatten(1).nanmedian(1).values
    positive = distance.masked_fill(~connected | (distance == 0.), float("nan"))
    fallback = positive.flatten(1).nanmedian(1).values
    variance = torch.where(median > 0., median, fallback).nan_to_num(1.).clamp_min(1e-12)
    return torch.exp(-distance / (2. * variance[:, None, None])).masked_fill(~connected, 0.), visible


@fp32_math
def feature_layer_norm(features):
    return F.layer_norm(features.float(), (features.shape[-1],))


def graph_mean(values, valid):
    return values.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)


@torch.no_grad()
@fp32_math
def teacher_projection(pre, post, weights, visible, rho):
    """Euclidean projection onto the weighted graph-gradient half-space."""
    degree = weights.sum(-1)
    active = degree.gt(0.).any(-1)
    mean_degree = degree.sum(-1) / visible.sum(-1).clamp_min(1)
    laplacian = (torch.diag_embed(degree) - weights) / mean_degree.clamp_min(1e-12)[:, None, None]
    # Center before applying L to avoid cancellation on nearly constant features.
    centered_pre = pre - pre[:, :1]
    direction = laplacian @ centered_pre
    energy_pre = (centered_pre * direction).sum((1, 2)).clamp_min(0.)
    centered_post = post - post[:, :1]
    alignment = (centered_post * direction).sum((1, 2))
    denominator = direction.square().sum((1, 2))
    valid = active & (denominator > 1e-12)
    strength = ((rho * energy_pre - alignment).relu()
                / denominator.clamp_min(1e-12)).masked_fill(~valid, 0.)
    correction = strength[:, None, None] * direction
    target = post + correction
    energy_post = (centered_post * (laplacian @ centered_post)).sum((1, 2)).clamp_min(0.)
    energy_scale = (energy_pre * energy_post).sqrt().clamp_min(1e-12)
    alignment_after = ((target - target[:, :1]) * direction).sum((1, 2))
    stats = {
        "lambda": graph_mean(strength, valid),
        "active_fraction": graph_mean((strength > 0.).float(), valid),
        "gradient_alignment": graph_mean(alignment / energy_scale, valid),
        "energy_pre": graph_mean(energy_pre, valid),
        "energy_post": graph_mean(energy_post, valid),
        "constraint_gap_max": (rho * energy_pre - alignment_after).relu().masked_fill(~valid, 0.).max(),
        "correction_rms": graph_mean(
            (correction.square().sum((1, 2)) / (visible.sum(-1).clamp_min(1) * pre.shape[-1])).sqrt(),
            valid),
    }
    return target, stats


def symmetric_laplacian(weights, connected, degree):
    inverse = degree.clamp_min(1e-12).rsqrt().masked_fill(~connected, 0.)
    affinity = weights * inverse[:, :, None] * inverse[:, None, :]
    return torch.diag_embed(connected.to(weights.dtype)) - affinity


def normalized_energy(normalized_features, laplacian, visible):
    count = (2. * visible.sum(-1)).clamp_min(1.)
    return ((normalized_features * (laplacian @ normalized_features)).sum((1, 2)) / count).clamp(0., 1.)


@fp32_math
def student_floor(pre, post, weights, visible, rho):
    """Relative graph energy floor with a detached pre-GNN reference."""
    degree = weights.sum(-1)
    connected = degree > 0
    laplacian = symmetric_laplacian(weights, connected, degree)
    normalized_pre = F.normalize(pre.detach(), dim=-1, eps=1e-6)
    normalized_post = F.normalize(post, dim=-1, eps=1e-6)
    energy_pre = normalized_energy(normalized_pre, laplacian, visible)
    energy_post = normalized_energy(normalized_post, laplacian, visible)
    valid = connected.any(-1)
    loss = (rho * energy_pre - energy_post).relu().masked_fill(~valid, 0.)
    return loss.mean(), {
        "energy_pre": graph_mean(energy_pre, valid),
        "energy_post": graph_mean(energy_post.detach(), valid),
        "active_fraction": graph_mean((loss.detach() > 0).float(), valid),
        "valid_graphs": valid.sum().float(),
    }


@torch.no_grad()
def teacher_targets(graphs, centers, object_pre, object_post, edge_pre, edge_post, rho):
    results = []
    stats = {}
    for name, layout, pre, post, (weights, visible) in zip(
            ("object", "edge"), (graphs.nodes, graphs.edges),
            (object_pre, edge_pre), (object_post, edge_post), graphs.weights(centers)):
        projected, diagnostics = teacher_projection(
            layout.pack(feature_layer_norm(pre)), layout.pack(feature_layer_norm(post)),
            weights, visible, rho)
        results.append(layout.unpack(projected))
        stats.update({f"amsa_teacher_{name}_{key}": value for key, value in diagnostics.items()})
    return (*results, stats)


def student_regularizer(graphs, centers, object_pre, object_post, edge_pre, edge_post,
                        object_visible, edge_visible, rho):
    losses = []
    stats = {}
    visible_graphs = graphs.weights(centers, object_visible, edge_visible)
    for name, layout, pre, post, (weights, visible) in zip(
            ("object", "edge"), (graphs.nodes, graphs.edges),
            (object_pre, edge_pre), (object_post, edge_post), visible_graphs):
        loss, diagnostics = student_floor(
            layout.pack(pre.detach()), layout.pack(post), weights, visible, rho)
        losses.append(loss)
        stats.update({f"amsa_student_{name}_{key}": value for key, value in diagnostics.items()})
    return sum(losses), stats


@fp32_math
def latent_mse(prediction, target, valid=None, sample_weights=None):
    """Per-element MSE, without rescaling the projected teacher rows."""
    errors = (prediction - target.detach()).square().mean(-1)
    weights = torch.ones_like(errors) if sample_weights is None else sample_weights
    if valid is not None:
        weights = weights * valid
    return (errors * weights).sum() / weights.sum().clamp_min(1e-8)
