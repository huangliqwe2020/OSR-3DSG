"""Complementary teacher targets and the full-view student energy floor."""
import math

import torch
from torch.nn import functional as F

from src.pretrain import amsa
from src.pretrain.precision import fp32_math


MASKED_SPECTRAL = "masked_spectral"
FULL_VIEW_COSINE = "full_view_cosine"


def validate_settings(settings):
    for name in ("object", "edge"):
        for parameter in ("beta", "eta"):
            value = settings[name][parameter]
            if not math.isfinite(value) or value < 0 or (parameter == "eta" and value == 0):
                raise ValueError(f"TSSA requires positive eta and nonnegative beta ({name})")
    if settings.get("teacher_only", False):
        return
    amsa.validate_settings(settings["rho"], settings["spectral_weight"])
    if settings.get("student_regularizer", MASKED_SPECTRAL) not in (
            MASKED_SPECTRAL, FULL_VIEW_COSINE):
        raise ValueError("Unknown TSSA student regularizer")
    for parameter in ("pre_edge_vcr_weight", "pre_edge_covariance_ratio"):
        value = settings[parameter]
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"TSSA requires finite nonnegative {parameter}")
    for parameter in ("post_edge_variance_weight", "post_edge_covariance_weight"):
        weight = settings.get(parameter, 0.)
        if not math.isfinite(weight) or weight < 0:
            raise ValueError(f"TSSA requires finite nonnegative {parameter}")
        if weight > 0 and settings.get("student_regularizer") != FULL_VIEW_COSINE:
            raise ValueError(f"{parameter} uses the TSSA full-view MMG forward")


@torch.no_grad()
@fp32_math
def complementary_target(pre, post, weights, visible, beta, eta):
    """Solve the padded SPD systems in FP32 and match JEPA's latent scale."""
    x = F.normalize(pre.float(), dim=-1, eps=1e-6)
    p = F.normalize(post.float(), dim=-1, eps=1e-6)
    degree = weights.sum(-1)
    sizes = visible.sum(-1)
    mean_degree = degree.sum(-1) / sizes.clamp_min(1)
    laplacian = (torch.diag_embed(degree) - weights) / mean_degree.clamp_min(1e-6)[:, None, None]
    eye = torch.eye(weights.shape[-1], dtype=weights.dtype, device=weights.device)
    system = (1. + eta) * eye + beta * laplacian
    rhs = p + eta * x + beta * (laplacian @ x)
    solution = torch.linalg.solve(system, rhs)
    target = F.normalize(solution, dim=-1, eps=1e-6)

    connected = degree > 0.
    normalized_laplacian = amsa.symmetric_laplacian(weights, connected, degree)
    valid = connected.any(-1)
    stats = {
        "valid_graphs": valid.sum().float(),
        **{f"e_{name}": amsa.graph_mean(
            amsa.normalized_energy(features, normalized_laplacian, visible), valid)
           for name, features in (("pre", x), ("post", p), ("target", target))},
        "solve_relative_residual_max": (
            (system @ solution - rhs).flatten(1).norm(dim=-1)
            / rhs.flatten(1).norm(dim=-1).clamp_min(1e-6)).max(),
    }
    # Sum of off-diagonal dot products in each graph, without an N x N
    # similarity matrix. Padded rows are zero and excluded from the count.
    pair_count = sizes * (sizes - 1)
    cosine_sum = x.sum(1).square().sum(-1) - x.square().sum((1, 2))
    stats["cosine_graphs"] = (pair_count > 0).sum().float()
    stats["pre_pairwise_cos"] = amsa.graph_mean(
        (cosine_sum / pair_count.clamp_min(1)).clamp(-1., 1.), pair_count > 0)
    return target * math.sqrt(pre.shape[-1]), stats


@torch.no_grad()
def teacher_targets(graphs, centers, object_pre, object_post, edge_pre, edge_post, settings):
    targets = []
    stats = {}
    for name, layout, pre, post, (weights, visible) in zip(
            ("object", "edge"), (graphs.nodes, graphs.edges),
            (object_pre, edge_pre), (object_post, edge_post), graphs.weights(centers)):
        target, diagnostics = complementary_target(
            layout.pack(pre), layout.pack(post), weights, visible, **settings[name])
        targets.append(layout.unpack(target))
        stats.update({
            f"tssa_teacher_{key}_{name}": value for key, value in diagnostics.items()
        })
    return (*targets, stats)


def summarize_diagnostics(stats):
    """Stable names shared by the training and online probe logs."""
    return {
        "pre_edge_pairwise_cos": stats["tssa_teacher_pre_pairwise_cos_edge"],
        **{f"teacher_e_{stage}_{name}": stats[f"tssa_teacher_e_{stage}_{name}"]
           for name in ("object", "edge") for stage in ("pre", "post", "target")},
    }


@fp32_math
def intra_graph_cosine_energy(features, layout):
    """Compute 1 minus the mean distinct-pair cosine in each graph."""
    norms = features.norm(dim=-1, keepdim=True)
    null = norms < 1e-6
    unit = (features / norms.clamp_min(1e-6)).masked_fill(null, 0.)
    # Give near-zero rows one shared unit direction so an all-zero graph
    # has zero energy as well. Nonzero rows retain their usual cosines.
    packed = layout.pack(torch.cat((unit, null.to(unit.dtype)), dim=-1))
    size = layout.present.sum(-1)
    mean = packed.sum(1) / size.clamp_min(1)[:, None]
    centered = (packed - mean[:, None]).masked_fill(~layout.present[..., None], 0.)
    # For unit vectors this centered sum equals the off-diagonal cosine
    # formula and avoids a pair matrix and cancellation near collapse.
    return (centered.square().sum((1, 2)) / (size - 1).clamp_min(1)).clamp(0., 2.)


def full_view_regularizer(graphs, object_pre, object_post, edge_pre, edge_post, rho):
    losses = []
    diagnostics = {}
    for kind, layout, pre, post in (
            ("object", graphs.nodes, object_pre, object_post),
            ("edge", graphs.edges, edge_pre, edge_post)):
        pre_energy = intra_graph_cosine_energy(pre.detach(), layout)
        post_energy = intra_graph_cosine_energy(post, layout)
        valid = layout.present.sum(-1) > 1
        floor = (rho * pre_energy - post_energy).relu().masked_fill(~valid, 0.)
        losses.append(floor.mean())
        prefix = f"tssa_student_full_{kind}_"
        diagnostics.update({
            prefix + "energy_pre": amsa.graph_mean(pre_energy, valid),
            prefix + "energy_post": amsa.graph_mean(post_energy.detach(), valid),
            prefix + "cosine_post": amsa.graph_mean(1. - post_energy.detach(), valid),
            prefix + "active_fraction": amsa.graph_mean(floor.detach().gt(0.).float(), valid),
            prefix + "valid_graphs": valid.sum().float(),
        })
    return sum(losses), diagnostics
