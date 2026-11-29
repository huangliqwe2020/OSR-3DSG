"""DINO/Barlow alignment and JEPA prediction of post-MMG embeddings.

Every edge learns two complementary readouts from the same MMG embedding:
an augmentation-invariant semantic representation and an SO(2)-equivariant
horizontal direction.  The readouts are pre-training-only; the encoders and
MMG are the transferable representation.
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.pretrain.mvil_lite import barlow_twins_loss
from src.pretrain.dino_curriculum import select_curriculum_edges, select_visible_edges
from src.pretrain.mvil_sg_barlow import (
    MVILSGBarlowProjector, mvil_sg_barlow_twins_loss)
from src.pretrain.direction_targets import (
    bbox_direction_targets, confidence_binary_loss, confidence_vector_loss,
    axis_balanced_binary_loss, raw_axis_coordinate_loss)
from src.pretrain.partial_order import (
    CosineAxisDirection, partial_order_targets, partial_order_hinge,
    partial_order_visible)
from src.pretrain.reliable_context import sample_reliable_masks, context_support
from src.pretrain.relation_health import relation_health
from src.pretrain import amsa, tssa
from src.pretrain.precision import fp32_math
from src.model.toll_geometry import preprocess_object_descriptor, object_spatial_features


DIRECTION_NAMES = ("right", "left", "front", "behind")


class MLPProjector(nn.Module):
    def __init__(self, in_dim, out_dim, output_norm=True):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim), nn.GELU(), nn.Linear(in_dim, out_dim))
        self.output_norm = output_norm

    def forward(self, x):
        x = self.net(x)
        return F.normalize(x, dim=-1) if self.output_norm else x


class NormalizeIdentity(nn.Module):
    """Parameter-free normalized view of a transferable raw feature block."""
    def forward(self, x):
        return F.normalize(x, dim=-1)


class RawAxisDirection(nn.Module):
    """Parameter-free readout of fixed XY blocks in raw GNN edge outputs."""
    def __init__(self, axis_dim):
        super().__init__()
        self.axis_dim = int(axis_dim)

    def blocks(self, edge):
        return edge[:, :2 * self.axis_dim].reshape(-1, 2, self.axis_dim)

    def coordinates(self, edge):
        return self.blocks(edge).mean(-1)

    def forward(self, edge):
        return F.normalize(self.coordinates(edge), dim=-1)


class IndependentAxisDirection(nn.Module):
    """Independent full-input X/Y projectors; no reserved raw dimensions.

    Each scalar readout is shared by discrete and continuous geometry losses.
    The projected features remain 128D by default; they are not tiled copies
    of an axis coordinate. EMA copies permit matched teacher-side evaluation.
    """
    def __init__(self, in_dim, hidden_dim=256, out_dim=128):
        super().__init__()
        def projector():
            return nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU(),
                                 nn.Linear(hidden_dim, out_dim), nn.LayerNorm(out_dim))
        self.projector_x, self.projector_y = projector(), projector()
        self.coordinate_x, self.coordinate_y = nn.Linear(out_dim, 1), nn.Linear(out_dim, 1)

    def project(self, edge):
        return {axis: F.normalize(getattr(self, 'projector_' + axis)(edge), dim=-1)
                for axis in ('x', 'y')}

    def coordinates(self, edge):
        projected = self.project(edge)
        return torch.cat([getattr(self, 'coordinate_' + axis)(projected[axis])
                          for axis in ('x', 'y')], dim=-1)

    def blocks(self, edge):
        return self.coordinates(edge).unsqueeze(-1)

    def forward(self, edge):
        return F.normalize(self.coordinates(edge), dim=-1)


class CosinePrototypeHead(nn.Module):
    """Cosine classifier prevents prototype norm from being a shortcut."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_dim, in_dim))
        nn.init.trunc_normal_(self.weight, std=0.02)

    def forward(self, x):
        return F.linear(F.normalize(x, dim=-1), F.normalize(self.weight, dim=-1))


class CardinalDirectionHead(nn.Module):
    """Fixed world-frame direction decoder with an exact semantic geometry."""
    def __init__(self, temperature=0.1, axis_signs=(1.0, 1.0)):
        super().__init__()
        self.temperature = float(temperature)
        sx, sy = float(axis_signs[0]), float(axis_signs[1])
        self.register_buffer("cardinal", torch.tensor([
            [sx, 0.0],    # right
            [-sx, 0.0],   # left
            [0.0, sy],    # front
            [0.0, -sy],   # behind
        ]))

    def forward(self, direction):
        direction = F.normalize(direction, dim=-1)
        return direction @ self.cardinal.T / self.temperature


def rotate_xy(x, angle):
    """Rotate [...,2] vectors by scalar or matching leading-dimension angles."""
    if not torch.is_tensor(angle):
        angle = x.new_tensor(angle)
    while angle.ndim < x.ndim - 1:
        angle = angle.unsqueeze(-1)
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack((c * x[..., 0] - s * x[..., 1],
                        s * x[..., 0] + c * x[..., 1]), dim=-1)


def direction_pseudo_labels(descriptor, edges, min_distance=1e-3,
                            dominance_margin=0.10,
                            source_relative_to_target=False,
                            semantic_axis_signs=(1.0, 1.0)):
    """Create source-to-target horizontal direction supervision.

    Labels are ``right(+x), left(-x), front(+y), behind(-y)``.  Continuous
    unit-vector supervision uses every sufficiently separated pair.  The
    four-way label excludes nearly diagonal pairs, whose discrete label is
    inherently unstable under small point/centroid perturbations.
    """
    src, dst = edges[0].long(), edges[1].long()
    if source_relative_to_target:
        delta = descriptor[src, :2] - descriptor[dst, :2]
    else:
        delta = descriptor[dst, :2] - descriptor[src, :2]
    distance = torch.linalg.vector_norm(delta, dim=-1)
    vector_valid = distance > min_distance
    unit = delta / distance.clamp_min(min_distance).unsqueeze(-1)
    semantic_unit = unit * unit.new_tensor(semantic_axis_signs)
    ax, ay = semantic_unit[:, 0].abs(), semantic_unit[:, 1].abs()
    x_dominant = ax > ay + dominance_margin
    y_dominant = ay > ax + dominance_margin
    label = torch.full((delta.shape[0],), -1, device=delta.device,
                       dtype=torch.long)
    label[x_dominant & (semantic_unit[:, 0] >= 0)] = 0
    label[x_dominant & (semantic_unit[:, 0] < 0)] = 1
    label[y_dominant & (semantic_unit[:, 1] >= 0)] = 2
    label[y_dominant & (semantic_unit[:, 1] < 0)] = 3
    class_valid = vector_valid & (label >= 0)
    return unit, label, vector_valid, class_valid


@fp32_math
def sharpen_center(logits, center, temperature):
    return F.softmax((logits - center.detach()) / temperature, dim=-1)


@fp32_math
@torch.no_grad()
def sinkhorn_knopp_teacher(logits, temperature, num_iters=3):
    """DINOv2 / SwAV Sinkhorn-Knopp balanced optimal transport on teacher logits."""
    if logits.shape[0] == 0:
        return logits.float()
    if logits.shape[0] < 2:
        return F.softmax(logits.float() / float(temperature), dim=-1)
    scaled = (logits.float() - logits.float().amax(dim=-1, keepdim=True)) / float(temperature)
    q = torch.exp(scaled).t().contiguous()  # [K, B]
    k_dim, b_dim = q.shape
    q /= q.sum().clamp_min(1e-12)
    for _ in range(max(int(num_iters), 1)):
        q /= q.sum(dim=1, keepdim=True).clamp_min(1e-12)
        q /= float(k_dim)
        q /= q.sum(dim=0, keepdim=True).clamp_min(1e-12)
        q /= float(b_dim)
    q *= float(b_dim)
    return q.t().contiguous()


@fp32_math
def distillation_cross_entropy(student_logits, teacher_probs):
    return -(teacher_probs.detach()
             * F.log_softmax(student_logits, dim=-1)).sum(-1).mean()


@fp32_math
def variance_covariance_regularization(z, variance_target=1.0, scale_unit_rows=True):
    """VICReg variance and covariance penalties with scale normalization."""
    if z.shape[0] < 2:
        zero = z.new_zeros(())
        return zero, zero
    # Projectors are unit-normalized. sqrt(D) restores unit expected variance
    # so the threshold has the same meaning for every projector dimension.
    if scale_unit_rows:
        z = z * math.sqrt(z.shape[-1])
    z = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    variance = F.relu(variance_target - std).mean()
    covariance = z.T @ z / max(z.shape[0] - 1, 1)
    covariance = covariance - torch.diag_embed(torch.diagonal(covariance))
    covariance = covariance.square().sum() / z.shape[-1]
    return variance, covariance


@fp32_math
def variance_regularization(z, variance_target=1.0):
    """Variance-only form for high-dimensional raw transferable features."""
    if z.shape[0] < 2:
        return z.new_zeros(())
    z = z * math.sqrt(z.shape[-1])
    z = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)
    return F.relu(variance_target - std).mean()


@fp32_math
def intra_scene_spectral_energy_floor(features, ref_features, group_ids,
                                      rho=0.85, valid_mask=None):
    """Scene-internal complete-graph Dirichlet energy floor on unit vectors.

    Enforces E_within(P_s) >= rho * E_within(X_s^{ref}) per scene s, where
        E_within(U_s) = (1 / (N_s - 1)) * sum_{i in s} ||u_i - mean_s||^2
                      = 1 - mean_within_pairwise_cosine(U_s).
    Reference features are strictly detached so gradients only prevent
    within-scene GNN over-smoothing without shrinking pre-GNN dispersion.
    """
    if valid_mask is not None:
        features = features[valid_mask]
        ref_features = ref_features[valid_mask]
        group_ids = group_ids[valid_mask]
    zero = features.new_zeros(())
    if features.shape[0] < 2:
        return zero, {'post_energy': zero, 'ref_energy': zero, 'active_fraction': zero}
    u_post = F.normalize(features.float(), dim=-1, eps=1e-6)
    u_ref = F.normalize(ref_features.detach().float(), dim=-1, eps=1e-6)
    _, inv, counts = torch.unique(
        group_ids.long(), return_inverse=True, return_counts=True)
    valid_g = counts >= 2
    if not valid_g.any():
        return zero, {'post_energy': zero, 'ref_energy': zero, 'active_fraction': zero}
    num_groups = counts.shape[0]
    denom_mean = counts.clamp_min(1).to(u_post.dtype)[:, None]
    denom_var = (counts[valid_g].to(u_post.dtype) - 1.0)

    post_sums = u_post.new_zeros((num_groups, u_post.shape[-1]))
    post_sums.index_add_(0, inv, u_post)
    post_means = post_sums / denom_mean
    post_centered_sq = (u_post - post_means[inv]).square().sum(dim=-1)
    post_num = u_post.new_zeros((num_groups,))
    post_num.index_add_(0, inv, post_centered_sq)
    post_energy = (post_num[valid_g] / denom_var).clamp(0.0, 2.0)

    with torch.no_grad():
        ref_sums = u_ref.new_zeros((num_groups, u_ref.shape[-1]))
        ref_sums.index_add_(0, inv, u_ref)
        ref_means = ref_sums / denom_mean
        ref_centered_sq = (u_ref - ref_means[inv]).square().sum(dim=-1)
        ref_num = u_ref.new_zeros((num_groups,))
        ref_num.index_add_(0, inv, ref_centered_sq)
        ref_energy = (ref_num[valid_g] / denom_var).clamp(0.0, 2.0)

    deficit = F.relu(float(rho) * ref_energy - post_energy)
    loss = deficit.mean()
    stats = {
        'post_energy': post_energy.mean().detach(),
        'ref_energy': ref_energy.mean().detach(),
        'active_fraction': (deficit > 0).float().mean().detach(),
    }
    return loss, stats


@fp32_math
def cosine_alignment(x, y):
    return (1.0 - (F.normalize(x, dim=-1)
                   * F.normalize(y.detach(), dim=-1)).sum(-1)).mean()


def masked_cosine_alignment(x, y, valid=None):
    """Cosine alignment that is well-defined for an empty corruption set."""
    if valid is not None:
        x, y = x[valid], y[valid]
    if x.shape[0] == 0:
        return x.sum() * 0.0
    return cosine_alignment(x, y)


@fp32_math
def weighted_cosine_alignment(x, y, sample_weights):
    """Weighted mean over samples; teacher targets never receive gradients."""
    if sample_weights.shape != x.shape[:1] or y.shape != x.shape:
        raise ValueError('Cosine weights must match the sample dimension')
    if x.shape[0] == 0:
        return x.sum() * 0.0
    values = 1.0 - (F.normalize(x, dim=-1)
                    * F.normalize(y.detach(), dim=-1)).sum(-1)
    return (values * sample_weights).sum() / sample_weights.sum().clamp_min(1e-8)


@torch.no_grad()
@fp32_math
def jepa_prediction_diagnostics(prediction, target, valid=None, groups=None):
    """Distinguish useful prediction from agreement with a common direction.

    Targets are permuted deterministically without changing training or RNG.
    The same-scene comparison controls for differences between scene contexts.
    """
    if valid is not None:
        prediction, target = prediction[valid], target[valid]
        groups = groups[valid] if groups is not None else None
    prediction, target = F.normalize(prediction, dim=-1), F.normalize(target, dim=-1)
    count, dim = target.shape
    zero = target.new_zeros(())
    if count == 0:
        return dict.fromkeys((
            'samples', 'matched_loss', 'shuffled_loss', 'shuffle_gap',
            'same_scene_shuffle_gap', 'same_scene_shuffle_samples',
            'teacher_distinct_cosine', 'teacher_scaled_std', 'constant_mean_loss'), zero)
    matched = 1.0 - (prediction * target).sum(-1)
    shuffled = 1.0 - (prediction * target.roll(1, 0)).sum(-1)
    mean_target = F.normalize(target.mean(0, keepdim=True), dim=-1)
    distinct_cosine = ((target.sum(0).square().sum() - count)
                       / (count * (count - 1))) if count > 1 else zero
    same_scene_gap = zero
    same_scene_samples = target.new_tensor(0)
    if groups is not None and count > 1:
        order = torch.argsort(groups, stable=True)
        sorted_groups = groups[order]
        _, counts = torch.unique_consecutive(sorted_groups, return_counts=True)
        if (counts > 1).any():
            offsets = counts.cumsum(0) - counts
            group_ids = torch.repeat_interleave(
                torch.arange(counts.shape[0], device=groups.device), counts)
            pos = torch.arange(count, device=groups.device) - offsets[group_ids]
            rolled_pos = (pos - 1) % counts[group_ids]
            rolled_order = order[offsets[group_ids] + rolled_pos]
            keep = counts[group_ids] > 1
            order_k = order[keep]
            within = 1.0 - (prediction[order_k] * target[rolled_order[keep]]).sum(-1)
            gaps = within - matched[order_k]
            same_scene_gap = gaps.mean()
            same_scene_samples = target.new_tensor(gaps.numel())
    return {
        'samples': target.new_tensor(count),
        'matched_loss': matched.mean(),
        'shuffled_loss': shuffled.mean(),
        'shuffle_gap': (shuffled - matched).mean(),
        'same_scene_shuffle_gap': same_scene_gap,
        'same_scene_shuffle_samples': same_scene_samples,
        'teacher_distinct_cosine': distinct_cosine,
        'teacher_scaled_std': target.std(0, unbiased=False).mean() * math.sqrt(dim),
        'constant_mean_loss': (1.0 - (target * mean_target).sum(-1)).mean(),
    }


def symmetric_info_nce(z1, z2, temperature=0.2, valid=None):
    """Same-token cross-view discrimination with in-batch negatives."""
    if valid is not None:
        z1, z2 = z1[valid], z2[valid]
    if z1.shape[0] < 2:
        return z1.new_zeros(())
    z1, z2 = F.normalize(z1, dim=-1), F.normalize(z2, dim=-1)
    logits = z1 @ z2.T / temperature
    labels = torch.arange(z1.shape[0], device=z1.device)
    return 0.5 * (F.cross_entropy(logits, labels)
                  + F.cross_entropy(logits.T, labels))


@fp32_math
def cross_covariance_regularization(invariant, directional):
    """Discourage the invariant readout from duplicating XY direction."""
    if invariant.shape[0] < 2:
        return invariant.new_zeros(())
    x = invariant - invariant.mean(0, keepdim=True)
    y = directional - directional.mean(0, keepdim=True)
    x = x / x.std(0, unbiased=False, keepdim=True).clamp_min(1e-4)
    y = y / y.std(0, unbiased=False, keepdim=True).clamp_min(1e-4)
    correlation = x.T @ y / x.shape[0]
    return correlation.square().mean()


def prototype_balance_loss(logits, temperature=0.1):
    """Batch-level uniform-use prior; it does not use semantic labels."""
    if not logits.numel():
        return logits.new_zeros(())
    mean_probability = F.softmax(logits / temperature, dim=-1).mean(0)
    return (mean_probability * torch.log(
        mean_probability.clamp_min(1e-8) * logits.shape[-1])).sum()


@torch.no_grad()
def prototype_usage(logits, temperature=0.07, center=None,
                    norm_mode='centering', sinkhorn_iters=3):
    """Normalized entropy and active-code ratio for collapse diagnostics."""
    if not logits.numel():
        zero = logits.new_zeros(())
        return zero, zero
    if norm_mode == 'sinkhorn':
        probability = sinkhorn_knopp_teacher(
            logits, temperature, sinkhorn_iters).mean(0)
    else:
        centered = logits if center is None else logits - center
        probability = F.softmax(centered / temperature, dim=-1).mean(0)
    entropy = -(probability * probability.clamp_min(1e-8).log()).sum()
    entropy = entropy / math.log(max(logits.shape[-1], 2))
    active = (probability > (0.1 / logits.shape[-1])).float().mean()
    return entropy, active


class CTARMiBOT(nn.Module):
    """EMA latent targets with switchable DINO or student/student Barlow loss."""
    def __init__(self, relation_head, object_encoder=None, mmg=None,
                 obj_mlp=None, rel_proj=None, semantic_dim=128,
                 proto_dim=256, teacher_momentum=0.996,
                 variance_weight=1.0, covariance_weight=0.04,
                 raw_variance_weight=10.0,
                 raw_vcr_variance_weight=0.0,
                 raw_vcr_covariance_weight=0.0,
                 intra_scene_energy_weight=0.0,
                 intra_scene_energy_rho=0.85,
                 raw_mean_anchor_weight=0.0,
                 object_pre_weight=0.5, object_raw_transport_weight=0.0,
                 direction_weight=1.0,
                 direction_margin=0.10, direction_vector_weight=1.0,
                 direction_class_weight=0.5,
                 direction_equivariance_weight=0.05,
                 edge_equivariant_dim=0,
                 edge_direct_invariant=False,
                 edge_feature_equivariance_weight=0.0,
                 direction_class_temperature=0.1,
                 structural_edge_drop_ratio=0.0,
                 structural_topology_k=0, structural_topology_hops=1,
                 structural_mask_mode='local_random',
                 structural_target_blocks=1,
                 masked_edge_latent_prediction=False,
                 masked_edge_geometry_mode='full_19d',
                 paired_edge_masking=False,
                 factorization_weight=0.0,
                 prototype_balance_weight=0.0,
                 direction_source_relative_to_target=False,
                 direction_axis_signs=(1.0, 1.0),
                 object_contrast_weight=0.0,
                 edge_contrast_weight=0.0,
                 triplet_contrast_weight=0.0,
                 contrast_temperature=0.2,
                 endpoint_context_drop=0.0,
                 object_local_weight=0.0,
                 object_latent_weight=0.0, edge_latent_weight=0.0,
                 object_semantic_group_weight=0.0,
                 object_semantic_group_max_entropy=0.95,
                 object_semantic_group_min_margin=0.0,
                 object_semantic_group_min_keep=0.25,
                 object_semantic_group_init_samples=2048,
                 object_neighbor_weight=0.0,
                 object_neighbor_bank_size=16384,
                 object_neighbor_topk=16,
                 object_neighbor_min_bank=2048,
                 object_neighbor_teacher_temperature=0.05,
                 object_neighbor_student_temperature=0.10,
                 object_neighbor_max_entropy=0.95,
                 object_neighbor_max_view_jsd=0.05,
                 object_neighbor_bank_momentum=0.90,
                 object_neighbor_max_age=1000,
                 cross_view_alignment='dino',
                 barlow_redundancy_lambda=0.005,
                 barlow_normalize_by_dim=True,
                 barlow_dim=None,
                 barlow_implementation='population',
                 barlow_require_visible_endpoints=False,
                 dino_visible_pairs_only=False,
                 dino_teacher_norm='centering',
                 dino_sinkhorn_iters=3,
                 jepa_diagnostics=False,
                 topology_masking_mode='edge_drop',
                 student_object_mask_ratios=(0.0, 0.5),
                 student_edge_mask_ratios=(0.5, 0.0),
                 min_visible_context_nodes=1,
                 min_visible_context_neighbors=0,
                 reliable_context_masking=False,
                 object_jepa_scope='masked',
                 object_jepa_masked_weight=1.0,
                 object_jepa_visible_weight=1.0,
                 object_pre_latent_weight=0.0,
                 object_pre_latent_scope='all',
                 edge_pre_latent_weight=0.0,
                 student_mmg_residual=True,
                 direction_classifier_mode='cardinal',
                 direction_supervise_masked_edges=False,
                 direction_target_mode='dominant_axis',
                 direction_bbox_margin_m=0.02,
                 direction_bbox_relative_margin=0.05,
                 direction_confidence_scale=0.25,
                 direction_raw_axis_dim=0,
                 direction_axis_weight=0.0,
                 direction_axis_projector_dim=128,
                 direction_axis_projector_hidden_dim=256,
                 direction_order_margin=.1,
                 direction_order_noise_multiplier=3.,
                 dino_edge_curriculum=False,
                 dino_edge_min_visible_endpoints=0,
                 object_jepa_post_only=False,
                 object_raw_dino_weight=0.,
                 edge_raw_dino_weight=0.,
                 amsa_rho=None, amsa_spectral_weight=1.0, tssa_settings=None):
        super().__init__()
        self.tssa_settings = tssa_settings
        self.tssa_teacher_only = bool(tssa_settings and tssa_settings.get('teacher_only', False))
        self.tssa_full_view_cosine = False
        self.tssa_post_edge_variance_weight = 0.
        self.tssa_post_edge_covariance_weight = 0.
        if tssa_settings is not None:
            if amsa_rho is not None or cross_view_alignment != 'none':
                raise ValueError("This TSSA experiment requires JEPA without AMSA or cross-view alignment")
            tssa.validate_settings(tssa_settings)
            if self.tssa_teacher_only:
                if mmg is None or not mmg.residual_enabled or topology_masking_mode != 'complementary_tokens':
                    raise ValueError('Teacher-only TSSA replaces the teacher MMG residual in token JEPA')
            else:
                self.tssa_full_view_cosine = (
                    tssa_settings.get('student_regularizer') == tssa.FULL_VIEW_COSINE)
                self.tssa_post_edge_variance_weight = tssa_settings.get('post_edge_variance_weight', 0.)
                self.tssa_post_edge_covariance_weight = tssa_settings.get('post_edge_covariance_weight', 0.)
                amsa_rho = tssa_settings['rho']
                amsa_spectral_weight = tssa_settings['spectral_weight']
        self.amsa_rho = None if amsa_rho is None else float(amsa_rho)
        self.amsa_spectral_weight = float(amsa_spectral_weight)
        if self.amsa_rho is not None:
            amsa.validate_settings(self.amsa_rho, self.amsa_spectral_weight)
            if (mmg is None or mmg.residual_enabled or
                    topology_masking_mode != 'complementary_tokens' or
                    (tssa_settings is None and cross_view_alignment != 'dino') or
                    object_jepa_post_only or
                    edge_raw_dino_weight or masked_edge_latent_prediction):
                raise ValueError("Spectral targets require pure post-MMG and token JEPA")
        self.object_jepa_scope = str(object_jepa_scope)
        self.object_jepa_post_only = bool(object_jepa_post_only)
        self.object_raw_dino_weight = float(object_raw_dino_weight)
        if not math.isfinite(self.object_raw_dino_weight) or self.object_raw_dino_weight < 0:
            raise ValueError('object_raw_dino_weight must be finite and nonnegative')
        if self.object_raw_dino_weight > 0 and (
                cross_view_alignment != 'dino' or topology_masking_mode != 'complementary_tokens'):
            raise ValueError('Raw Object DINO requires complementary-token DINO')
        self.edge_raw_dino_weight = float(edge_raw_dino_weight)
        if not math.isfinite(self.edge_raw_dino_weight) or self.edge_raw_dino_weight < 0:
            raise ValueError('edge_raw_dino_weight must be finite and nonnegative')
        if self.edge_raw_dino_weight > 0 and (
                cross_view_alignment != 'dino' or topology_masking_mode != 'complementary_tokens'):
            raise ValueError('Raw Edge DINO requires complementary-token DINO')
        if (isinstance(dino_edge_min_visible_endpoints, bool)
                or dino_edge_min_visible_endpoints not in (0, 1, 2)):
            raise ValueError('dino_edge_min_visible_endpoints must be 0, 1 or 2')
        self.dino_edge_min_visible_endpoints = int(dino_edge_min_visible_endpoints)
        self.dino_teacher_norm = str(dino_teacher_norm).lower()
        if self.dino_teacher_norm not in ('centering', 'sinkhorn'):
            raise ValueError('dino_teacher_norm must be centering or sinkhorn')
        self.dino_sinkhorn_iters = int(dino_sinkhorn_iters)
        if self.dino_sinkhorn_iters < 1:
            raise ValueError('dino_sinkhorn_iters must be >= 1')
        self.object_jepa_masked_weight = float(object_jepa_masked_weight)
        self.object_jepa_visible_weight = float(object_jepa_visible_weight)
        self.object_pre_latent_weight = float(object_pre_latent_weight)
        self.object_pre_latent_scope = str(object_pre_latent_scope)
        self.edge_pre_latent_weight = float(edge_pre_latent_weight)
        if not math.isfinite(self.edge_pre_latent_weight) or self.edge_pre_latent_weight < 0:
            raise ValueError('edge_pre_latent_weight must be finite and nonnegative')
        if self.edge_pre_latent_weight > 0 and (
                topology_masking_mode != 'complementary_tokens' or masked_edge_latent_prediction):
            raise ValueError('Edge pre-GNN prediction requires contextualized complementary edge tokens')
        if self.object_pre_latent_scope not in ('masked', 'all'):
            raise ValueError('object_pre_latent_scope must be masked or all')
        if self.object_pre_latent_scope == 'masked' and topology_masking_mode != 'complementary_tokens':
            raise ValueError('Masked pre-GNN prediction requires complementary_tokens')
        if self.object_jepa_scope not in ('masked', 'all'):
            raise ValueError('object_jepa_scope must be masked or all')
        if any(not math.isfinite(x) or x <= 0 for x in (
                self.object_jepa_masked_weight, self.object_jepa_visible_weight)):
            raise ValueError('Object JEPA per-sample weights must be finite and positive')
        if not math.isfinite(self.object_pre_latent_weight) or self.object_pre_latent_weight < 0:
            raise ValueError('object_pre_latent_weight must be finite and nonnegative')
        if (self.object_jepa_scope == 'all' or self.object_pre_latent_weight > 0) and topology_masking_mode != 'complementary_tokens':
            raise ValueError('Dense object prediction requires complementary_tokens')
        self.direction_classifier_mode = str(direction_classifier_mode)
        if self.direction_classifier_mode not in ('cardinal', 'mlp', 'raw_axes', 'dual_projector', 'cosine_axes'):
            raise ValueError('Invalid direction_classifier_mode')
        self.direction_axis_projector_dim = int(direction_axis_projector_dim)
        self.direction_axis_projector_hidden_dim = int(direction_axis_projector_hidden_dim)
        self.direction_raw_axis_dim = int(direction_raw_axis_dim)
        self.direction_axis_weight = float(direction_axis_weight)
        if (self.direction_raw_axis_dim < 0
                or not math.isfinite(self.direction_axis_weight)
                or self.direction_axis_weight < 0):
            raise ValueError('Invalid raw direction dimension/weight')
        if (self.direction_raw_axis_dim or self.direction_classifier_mode == 'dual_projector') and (
                not math.isfinite(float(direction_class_temperature))
                or float(direction_class_temperature) <= 0):
            raise ValueError('Raw direction temperature must be finite and positive')
        if (self.direction_classifier_mode == 'raw_axes') != (self.direction_raw_axis_dim > 0):
            raise ValueError('raw_axes requires positive direction_raw_axis_dim, exclusively')
        self.direction_supervise_masked_edges = bool(direction_supervise_masked_edges)
        self.direction_target_mode = str(direction_target_mode)
        if self.direction_target_mode not in ('dominant_axis', 'bbox_multilabel', 'partial_order'):
            raise ValueError('Invalid direction_target_mode')
        self.direction_order_margin = float(direction_order_margin)
        self.direction_order_noise_multiplier = float(direction_order_noise_multiplier)
        if (self.direction_target_mode == 'partial_order') != (self.direction_classifier_mode == 'cosine_axes'):
            raise ValueError('partial_order requires cosine_axes, exclusively')
        if self.direction_target_mode == 'partial_order':
            if (topology_masking_mode != 'complementary_tokens'
                    or self.direction_supervise_masked_edges
                    or direction_vector_weight != 0 or self.direction_axis_weight != 0
                    or direction_equivariance_weight != 0 or direction_class_weight != 1
                    or edge_equivariant_dim != 0
                    or not 0 < self.direction_order_margin < 1
                    or not math.isfinite(self.direction_order_noise_multiplier)
                    or self.direction_order_noise_multiplier < 0):
                raise ValueError('Partial order requires visible token JEPA and hinge-only direction supervision')
        if self.direction_target_mode == 'bbox_multilabel' and self.direction_classifier_mode not in ('mlp', 'raw_axes', 'dual_projector'):
            raise ValueError('bbox_multilabel requires a multilabel direction readout')
        if self.direction_raw_axis_dim and (
                self.direction_target_mode != 'bbox_multilabel'
                or topology_masking_mode != 'complementary_tokens'
                or edge_equivariant_dim != 0 or self.direction_axis_weight <= 0):
            raise ValueError('Raw axes require bbox token JEPA, no legacy partition, and positive axis loss')
        if self.direction_classifier_mode == 'dual_projector' and (
                self.direction_target_mode != 'bbox_multilabel'
                or topology_masking_mode != 'complementary_tokens'
                or edge_equivariant_dim != 0 or self.direction_raw_axis_dim != 0
                or self.direction_axis_weight <= 0
                or self.direction_axis_projector_dim < 2
                or self.direction_axis_projector_hidden_dim < 2):
            raise ValueError('Dual projectors require full-input bbox token JEPA and valid projector dimensions')
        self.direction_bbox_margin_m = float(direction_bbox_margin_m)
        self.direction_bbox_relative_margin = float(direction_bbox_relative_margin)
        self.direction_confidence_scale = float(direction_confidence_scale)
        if (any(not math.isfinite(x) or x < 0 for x in (
                self.direction_bbox_margin_m, self.direction_bbox_relative_margin))
                or not math.isfinite(self.direction_confidence_scale)
                or self.direction_confidence_scale <= 0):
            raise ValueError('Invalid direction confidence/margin parameters')
        self.cross_view_alignment = str(cross_view_alignment).lower()
        if self.cross_view_alignment not in ('dino', 'barlow_twins', 'none'):
            raise ValueError('cross_view_alignment must be dino, barlow_twins or none')
        self.barlow_redundancy_lambda = float(barlow_redundancy_lambda)
        if (not math.isfinite(self.barlow_redundancy_lambda)
                or self.barlow_redundancy_lambda < 0):
            raise ValueError('barlow_redundancy_lambda must be finite and >= 0')
        self.barlow_normalize_by_dim = bool(barlow_normalize_by_dim)
        self.barlow_implementation = str(barlow_implementation).lower()
        self.barlow_require_visible_endpoints = bool(barlow_require_visible_endpoints)
        if self.barlow_implementation not in ('population', 'mvil_sg'):
            raise ValueError('barlow_implementation must be population or mvil_sg')
        if self.barlow_implementation == 'mvil_sg' and self.barlow_normalize_by_dim:
            raise ValueError('MVIL-SG uses a summed Barlow loss; set barlow_normalize_by_dim=false')
        self.dino_visible_pairs_only = bool(dino_visible_pairs_only)
        self.dino_edge_curriculum_enabled = bool(dino_edge_curriculum)
        self.dino_edge_hard_fraction = 0.
        if self.dino_edge_curriculum_enabled and (
                self.cross_view_alignment != 'dino' or not self.dino_visible_pairs_only):
            raise ValueError('DINO edge curriculum requires DINO and common visible edge pairs')
        self.jepa_diagnostics = bool(jepa_diagnostics)
        self.topology_masking_mode = str(topology_masking_mode).lower()
        if self.topology_masking_mode not in ('edge_drop', 'complementary_tokens'):
            raise ValueError('topology_masking_mode must be edge_drop or complementary_tokens')
        self.student_object_mask_ratios = tuple(float(x) for x in student_object_mask_ratios)
        self.student_edge_mask_ratios = tuple(float(x) for x in student_edge_mask_ratios)
        self.min_visible_context_nodes = max(1, int(min_visible_context_nodes))
        self.min_visible_context_neighbors = max(0, int(min_visible_context_neighbors))
        self.reliable_context_masking = bool(reliable_context_masking)
        if self.reliable_context_masking and (
                self.topology_masking_mode != 'complementary_tokens'
                or self.min_visible_context_neighbors < 2
                or self.min_visible_context_nodes < 2):
            raise ValueError('Reliable masking requires token topology and >=2 visible contexts')
        for ratios in (self.student_object_mask_ratios, self.student_edge_mask_ratios):
            if len(ratios) != 2 or any(not 0 <= x < 1 for x in ratios):
                raise ValueError('Student topology mask ratios must have two values in [0,1)')
        if self.tssa_full_view_cosine and self.student_object_mask_ratios[0] != 0.:
            raise ValueError('Full-view TSSA reuses view1 and requires no whole-object masking there')
        self.student_head = relation_head
        self.student_object = object_encoder
        self.student_mmg = mmg
        self.student_obj_mlp = obj_mlp
        self.student_rel_proj = rel_proj
        self.teacher_head = copy.deepcopy(relation_head)
        self.teacher_object = copy.deepcopy(object_encoder) if object_encoder is not None else None
        self.teacher_mmg = copy.deepcopy(mmg) if mmg is not None else None
        # Keep matching module/state layouts for parameter/buffer EMA, but
        # bypass ALL extra student Object/Edge residuals and their LayerNorms
        # when the student is configured to predict from raw contextual states.
        if self.student_mmg is not None and not student_mmg_residual:
            self.student_mmg.residual_enabled = False
        self.teacher_obj_mlp = copy.deepcopy(obj_mlp) if obj_mlp is not None else None
        self.teacher_rel_proj = copy.deepcopy(rel_proj) if rel_proj is not None else None

        relation_dim = 512 if mmg is not None else relation_head.geo_encoder[-1].out_features
        object_dim = 512 if mmg is not None else relation_head.anchor_encoder.global_norm.normalized_shape[0]
        object_pre_dim = 512 if mmg is not None else object_dim
        if 2 * self.direction_raw_axis_dim >= relation_dim:
            raise ValueError('Raw direction blocks must leave a nonempty relation semantic block')
        if self.topology_masking_mode == 'complementary_tokens':
            if mmg is None or getattr(mmg, 'depth', 0) < 2:
                raise ValueError('Complementary token JEPA needs at least two GNN layers for visible-edge context')
            if semantic_dim != object_dim or semantic_dim != relation_dim:
                raise ValueError('Raw GNN JEPA predictors and targets must have matching dimensions')
            if masked_edge_latent_prediction or edge_equivariant_dim != 0:
                raise ValueError('Token JEPA uses raw GNN embeddings, not endpoint/geometry prediction')

        # A fixed raw-output partition makes invariant/equivariant structure
        # part of the transferable MMG embedding.  With a zero equivariant
        # dimension this remains bit-for-bit compatible with legacy V4.
        self.edge_equivariant_dim = int(edge_equivariant_dim)
        if (self.edge_equivariant_dim < 0
                or self.edge_equivariant_dim >= relation_dim
                or self.edge_equivariant_dim % 2 != 0):
            raise ValueError(
                'edge_equivariant_dim must be an even value in [0, relation_dim)')
        if self.direction_raw_axis_dim > 0 and self.edge_equivariant_dim == 0:
            # Keep semantic DINO strictly orthogonal to the reserved raw XY
            # direction block [0 : 2*direction_raw_axis_dim].
            self.edge_invariant_dim = relation_dim - 2 * self.direction_raw_axis_dim
        else:
            self.edge_invariant_dim = relation_dim - self.edge_equivariant_dim
        self.edge_direct_invariant = bool(edge_direct_invariant)
        self.edge_representation_dim = (
            self.edge_invariant_dim if self.edge_direct_invariant
            else semantic_dim)
        self.student_edge_invariant = (
            NormalizeIdentity() if self.edge_direct_invariant else
            MLPProjector(self.edge_invariant_dim, semantic_dim))
        self.teacher_edge_invariant = copy.deepcopy(self.student_edge_invariant)
        self.student_object_post = MLPProjector(object_dim, semantic_dim)
        self.teacher_object_post = copy.deepcopy(self.student_object_post)
        # Optional independent Barlow heads leave the JEPA/DINO target space
        # and all existing predictors at semantic_dim.
        self.student_barlow_object = None
        self.student_barlow_edge = None
        if barlow_dim is not None and self.cross_view_alignment in ('barlow_twins', 'dino'):
            if int(barlow_dim) < 1:
                raise ValueError('barlow_dim must be >= 1')
            projector = (MVILSGBarlowProjector
                         if self.barlow_implementation == 'mvil_sg' else MLPProjector)
            self.student_barlow_object = projector(object_dim, int(barlow_dim))
            self.student_barlow_edge = projector(self.edge_invariant_dim, int(barlow_dim))
        elif self.cross_view_alignment == 'barlow_twins' and self.barlow_implementation == 'mvil_sg':
            raise ValueError('MVIL-SG requires independent Barlow heads; set barlow_dim')
        # Student-only JEPA predictors map partial/local context embeddings to
        # the clean EMA target space. No point, coordinate or label is decoded.
        self.student_object_predictor = MLPProjector(
            semantic_dim, semantic_dim, output_norm=self.amsa_rho is None)
        # A separate predictor avoids forcing pre/post teacher spaces through
        # one shared output. It consumes ONLY contextualized student features.
        self.student_object_pre_predictor = (
            MLPProjector(object_dim, object_pre_dim)
            if self.object_pre_latent_weight > 0 else None)
        self.student_edge_predictor = MLPProjector(
            self.edge_representation_dim, self.edge_representation_dim, output_norm=self.amsa_rho is None)
        # Independent pre-GNN teacher target: same raw post-GNN masked student
        # edge as the post target, never the student's pre-GNN mask token.
        # Preserve existing module initialization/RNG when enabling this head.
        with torch.random.fork_rng(devices=[]):
            self.student_edge_pre_predictor = (
                MLPProjector(self.edge_representation_dim, relation_dim)
                if self.edge_pre_latent_weight > 0 else None)
        # Optional topology-JEPA query. Hidden edges are excluded from MMG
        # propagation; their clean teacher latents are predicted afterwards
        # from the two contextualized endpoints and retained metric geometry.
        self.masked_edge_latent_prediction = bool(
            masked_edge_latent_prediction)
        geometry_dim = relation_head.geo_encoder[0].in_features
        self.masked_edge_geometry_mode = str(
            masked_edge_geometry_mode).lower()
        geometry_query_dims = {
            'full_19d': geometry_dim,
            'relative_pose_7d': 7,
            'none': 0,
        }
        if self.masked_edge_geometry_mode not in geometry_query_dims:
            raise ValueError(
                'masked_edge_geometry_mode must be full_19d, relative_pose_7d or none')
        masked_geometry_dim = geometry_query_dims[
            self.masked_edge_geometry_mode]
        self.student_masked_edge_predictor = (
            MLPProjector(object_dim * 2 + masked_geometry_dim,
                         self.edge_representation_dim)
            if self.masked_edge_latent_prediction else None)
        self.student_triplet = MLPProjector(object_dim * 2 + relation_dim,
                                            semantic_dim)
        self.teacher_triplet = copy.deepcopy(self.student_triplet)
        # Auxiliary direct constraint keeps the object backbone informative
        # instead of letting MMG compensate for a collapsed pre-MMG stream.
        self.student_object_pre = MLPProjector(object_pre_dim, semantic_dim)
        self.teacher_object_pre = copy.deepcopy(self.student_object_pre)
        # Maps post-MMG objects into the clean local-object teacher space.  It
        # starts in exactly the same coordinate system as the pre-MMG head.
        self.student_object_local = copy.deepcopy(self.student_object_pre)

        # Direction is a separate readout, not a mask that removes edges from
        # semantic alignment. Each edge learns invariance and direction.
        direction_input_dim = (self.edge_equivariant_dim
                               if self.edge_equivariant_dim > 0
                               else relation_dim)
        self.student_direction = (
            CosineAxisDirection(relation_dim)
            if self.direction_classifier_mode == 'cosine_axes' else
            IndependentAxisDirection(relation_dim, self.direction_axis_projector_hidden_dim,
                                     self.direction_axis_projector_dim)
            if self.direction_classifier_mode == 'dual_projector' else
            RawAxisDirection(self.direction_raw_axis_dim) if self.direction_raw_axis_dim else
            MLPProjector(direction_input_dim, 2))
        self.teacher_direction = (copy.deepcopy(self.student_direction)
                                  if self.direction_classifier_mode in ('dual_projector', 'cosine_axes') else None)
        self.student_direction_cls = CardinalDirectionHead(
            temperature=direction_class_temperature,
            axis_signs=direction_axis_signs)
        self.student_direction_classifier = (
            nn.Sequential(nn.Linear(direction_input_dim, 256), nn.GELU(), nn.Linear(256, 4))
            if self.direction_classifier_mode == 'mlp' else None)

        self.structural_edge_drop_ratio = float(structural_edge_drop_ratio)
        self.structural_topology_k = int(structural_topology_k)
        self.structural_topology_hops = int(structural_topology_hops)
        self.structural_mask_mode = str(structural_mask_mode).lower()
        if self.structural_mask_mode not in ('local_random', 'ego_blocks'):
            raise ValueError(
                'structural_mask_mode must be local_random or ego_blocks')
        self.structural_target_blocks = max(int(structural_target_blocks), 1)
        self.paired_edge_masking = bool(paired_edge_masking)
        if (self.structural_edge_drop_ratio > 0
                or (self.topology_masking_mode == 'complementary_tokens'
                    and max(self.student_edge_mask_ratios) > 0)):
            # Joint-embedding structural views corrupt only the MMG context.
            # There is deliberately no decoder and no reconstruction target.
            self.edge_mask_token = nn.Parameter(torch.zeros(relation_dim))
            nn.init.trunc_normal_(self.edge_mask_token, std=0.02)
        if (self.topology_masking_mode == 'complementary_tokens'
                and max(self.student_object_mask_ratios) > 0):
            self.object_mask_token = nn.Parameter(torch.zeros(object_dim))
            nn.init.trunc_normal_(self.object_mask_token, std=0.02)

        # The teacher-only comparison keeps the dormant head layout and
        # initialization order of the same DINO-off ARAP configuration.
        keep_prototypes = (self.cross_view_alignment != 'none' or tssa_settings is None
                           or self.tssa_teacher_only)
        self.edge_proto = (CosinePrototypeHead(self.edge_representation_dim, proto_dim)
                           if keep_prototypes else None)
        self.teacher_edge_proto = copy.deepcopy(self.edge_proto)
        self.object_proto = (CosinePrototypeHead(semantic_dim, proto_dim)
                             if keep_prototypes else None)
        self.teacher_object_proto = copy.deepcopy(self.object_proto)
        self.triplet_proto = (CosinePrototypeHead(semantic_dim, proto_dim)
                              if keep_prototypes else None)
        self.teacher_triplet_proto = copy.deepcopy(self.triplet_proto)
        for name in ("edge", "object", "triplet"):
            self.register_buffer(f"{name}_center",
                                 torch.zeros(1, proto_dim) if keep_prototypes else torch.empty(0, 0),
                                 persistent=keep_prototypes)

        # Optional semantic grouping route: clean EMA pre-MMG objects define
        # soft prototype targets that are predicted directly by transferable
        # raw post-MMG objects.  A cosine head (without an MLP projector) keeps
        # the semantic pressure on the 512-D downstream representation.
        self.object_semantic_group_weight = float(
            object_semantic_group_weight)
        self.object_semantic_group_max_entropy = float(
            object_semantic_group_max_entropy)
        self.object_semantic_group_min_margin = float(
            object_semantic_group_min_margin)
        self.object_semantic_group_min_keep = float(
            object_semantic_group_min_keep)
        self.object_semantic_group_init_samples = int(
            object_semantic_group_init_samples)
        self.student_object_semantic_proto = None
        self.teacher_object_semantic_proto = None
        if self.object_semantic_group_weight > 0:
            if not 0.0 < self.object_semantic_group_max_entropy <= 1.0:
                raise ValueError(
                    'object_semantic_group_max_entropy must be in (0,1]')
            if self.object_semantic_group_min_margin < 0.0:
                raise ValueError(
                    'object_semantic_group_min_margin must be non-negative')
            if not 0.0 < self.object_semantic_group_min_keep <= 1.0:
                raise ValueError(
                    'object_semantic_group_min_keep must be in (0,1]')
            if self.object_semantic_group_init_samples < proto_dim:
                raise ValueError(
                    'object_semantic_group_init_samples must be >= proto_dim')
            self.student_object_semantic_proto = CosinePrototypeHead(
                object_dim, proto_dim)
            self.teacher_object_semantic_proto = copy.deepcopy(
                self.student_object_semantic_proto)
            self.register_buffer(
                'object_semantic_group_center', torch.zeros(1, proto_dim))
            self.register_buffer(
                'object_semantic_init_bank', torch.zeros(
                    self.object_semantic_group_init_samples, object_pre_dim))
            self.register_buffer(
                'object_semantic_init_count', torch.zeros((), dtype=torch.long))
            self.register_buffer(
                'object_semantic_initialized', torch.zeros((), dtype=torch.bool))
        else:
            self.object_semantic_group_center = None

        self.student_temperature = 0.1
        self.teacher_temperature = 0.07
        self.teacher_momentum = teacher_momentum
        self.center_momentum = 0.9
        self.variance_weight = variance_weight
        self.covariance_weight = covariance_weight
        self.raw_variance_weight = raw_variance_weight
        self.raw_vcr_variance_weight = float(raw_vcr_variance_weight)
        self.raw_vcr_covariance_weight = float(raw_vcr_covariance_weight)
        self.intra_scene_energy_weight = float(intra_scene_energy_weight)
        self.intra_scene_energy_rho = float(intra_scene_energy_rho)
        if not 0.0 <= self.intra_scene_energy_rho <= 2.0:
            raise ValueError('intra_scene_energy_rho must be in [0, 2]')
        self.raw_mean_anchor_weight = float(raw_mean_anchor_weight)
        if not math.isfinite(self.raw_mean_anchor_weight) or self.raw_mean_anchor_weight < 0.0:
            raise ValueError('raw_mean_anchor_weight must be finite and nonnegative')
        self.object_pre_weight = object_pre_weight
        self.object_raw_transport_weight = float(object_raw_transport_weight)
        self.direction_weight = direction_weight
        self.direction_margin = direction_margin
        self.direction_vector_weight = direction_vector_weight
        self.direction_class_weight = direction_class_weight
        self.direction_equivariance_weight = direction_equivariance_weight
        self.edge_feature_equivariance_weight = float(
            edge_feature_equivariance_weight)
        self.factorization_weight = factorization_weight
        self.prototype_balance_weight = prototype_balance_weight
        self.direction_source_relative_to_target = bool(
            direction_source_relative_to_target)
        self.direction_axis_signs = tuple(float(x)
                                          for x in direction_axis_signs)
        self.object_contrast_weight = object_contrast_weight
        self.edge_contrast_weight = edge_contrast_weight
        self.triplet_contrast_weight = triplet_contrast_weight
        self.contrast_temperature = float(contrast_temperature)
        self.endpoint_context_drop = float(endpoint_context_drop)
        self.object_local_weight = float(object_local_weight)
        self.object_latent_weight = float(object_latent_weight)
        self.edge_latent_weight = float(edge_latent_weight)
        self.object_neighbor_weight = float(object_neighbor_weight)
        self.object_neighbor_bank_size = int(object_neighbor_bank_size)
        self.object_neighbor_topk = int(object_neighbor_topk)
        self.object_neighbor_min_bank = int(object_neighbor_min_bank)
        self.object_neighbor_teacher_temperature = float(
            object_neighbor_teacher_temperature)
        self.object_neighbor_student_temperature = float(
            object_neighbor_student_temperature)
        self.object_neighbor_max_entropy = float(object_neighbor_max_entropy)
        self.object_neighbor_max_view_jsd = float(
            object_neighbor_max_view_jsd)
        self.object_neighbor_bank_momentum = float(
            object_neighbor_bank_momentum)
        self.object_neighbor_max_age = int(object_neighbor_max_age)
        if self.object_neighbor_weight > 0:
            if self.object_neighbor_bank_size < 2:
                raise ValueError('object_neighbor_bank_size must be >= 2')
            if self.object_neighbor_topk < 2:
                raise ValueError('object_neighbor_topk must be >= 2')
            if min(self.object_neighbor_teacher_temperature,
                   self.object_neighbor_student_temperature) <= 0:
                raise ValueError('object neighbor temperatures must be > 0')
            if not 0.0 < self.object_neighbor_max_entropy <= 1.0:
                raise ValueError('object_neighbor_max_entropy must be in (0,1]')
            if self.object_neighbor_max_view_jsd <= 0:
                raise ValueError('object_neighbor_max_view_jsd must be > 0')
            if not 0.0 <= self.object_neighbor_bank_momentum < 1.0:
                raise ValueError(
                    'object_neighbor_bank_momentum must be in [0,1)')
            if self.object_neighbor_max_age < 1:
                raise ValueError('object_neighbor_max_age must be >= 1')
            # The bank contains one EMA raw pre-MMG feature per stable object
            # UID. The relational loss is evaluated directly on raw 512-D
            # MMG outputs, so a pre-training projector cannot absorb the gain.
            self.register_buffer(
                'object_neighbor_key_bank',
                torch.zeros(self.object_neighbor_bank_size, object_pre_dim))
            self.register_buffer(
                'object_neighbor_scene_bank',
                torch.full((self.object_neighbor_bank_size,), -1,
                           dtype=torch.long))
            self.register_buffer(
                'object_neighbor_uid_bank',
                torch.full((self.object_neighbor_bank_size,), -1,
                           dtype=torch.long))
            self.register_buffer(
                'object_neighbor_last_update',
                torch.full((self.object_neighbor_bank_size,), -1,
                           dtype=torch.long))
            self.register_buffer(
                'object_neighbor_valid_bank',
                torch.zeros(self.object_neighbor_bank_size, dtype=torch.bool))
            self.register_buffer(
                'object_neighbor_bank_ptr', torch.zeros((), dtype=torch.long))
            self.register_buffer(
                'object_neighbor_bank_step', torch.zeros((), dtype=torch.long))
        self._freeze_teacher()

    def _teacher_student_pairs(self):
        pairs = [
            (self.student_head, self.teacher_head),
            (self.student_object, self.teacher_object),
            (self.student_mmg, self.teacher_mmg),
            (self.student_obj_mlp, self.teacher_obj_mlp),
            (self.student_rel_proj, self.teacher_rel_proj),
            (self.student_edge_invariant, self.teacher_edge_invariant),
            (self.student_object_post, self.teacher_object_post),
            (self.student_object_pre, self.teacher_object_pre),
            (self.student_triplet, self.teacher_triplet),
            (self.student_direction, self.teacher_direction),
            (self.edge_proto, self.teacher_edge_proto),
            (self.object_proto, self.teacher_object_proto),
            (self.triplet_proto, self.teacher_triplet_proto),
            (self.student_object_semantic_proto,
             self.teacher_object_semantic_proto),
        ]
        return [(student, teacher) for student, teacher in pairs
                if student is not None and teacher is not None]

    def _freeze_teacher(self):
        for _, teacher in self._teacher_student_pairs():
            teacher.eval()
            for parameter in teacher.parameters():
                parameter.requires_grad_(False)

    def train(self, mode=True):
        """Keep EMA targets deterministic when the student enters train mode."""
        super().train(mode)
        for _, teacher in self._teacher_student_pairs():
            teacher.eval()
        return self

    @torch.no_grad()
    def update_teacher(self, momentum=None):
        momentum = self.teacher_momentum if momentum is None else momentum
        ema_sources, ema_targets = [], []
        for student, teacher in self._teacher_student_pairs():
            for source, target in zip(student.parameters(), teacher.parameters()):
                ema_sources.append(source.data)
                ema_targets.append(target.data)
            teacher_buffers = dict(teacher.named_buffers())
            for name, source in student.named_buffers():
                # The teacher's target-mixture schedule is external to EMA.
                # Its student counterpart stays at 1 for the unit-weight sum.
                if teacher is self.teacher_mmg and name == 'context_residual_weight':
                    continue
                target = teacher_buffers[name]
                # EMA floating buffers (e.g. BN statistics), copy counters.
                if target.dtype.is_floating_point:
                    ema_sources.append(source.data)
                    ema_targets.append(target.data)
                else:
                    target.data.copy_(source.data)
        if ema_targets:
            torch._foreach_mul_(ema_targets, momentum)
            torch._foreach_add_(ema_targets, ema_sources, alpha=1.0 - momentum)

    @torch.no_grad()
    def update_center(self, edge_logits, object_logits, triplet_logits,
                      object_semantic_logits=None):
        updates = ((self.edge_center, edge_logits),
                   (self.object_center, object_logits),
                   (self.triplet_center, triplet_logits))
        for center, logits in updates:
            if logits.numel():
                center.mul_(self.center_momentum).add_(
                    logits.mean(0, keepdim=True),
                    alpha=1.0 - self.center_momentum)
        if (self.object_semantic_group_center is not None
                and object_semantic_logits is not None
                and object_semantic_logits.numel()):
            self.object_semantic_group_center.mul_(
                self.center_momentum).add_(
                    object_semantic_logits.mean(0, keepdim=True),
                    alpha=1.0 - self.center_momentum)

    def set_teacher_temperature(self, temperature):
        self.teacher_temperature = float(temperature)

    def set_teacher_mmg_residual_weight(self, weight):
        if self.student_mmg is None or self.teacher_mmg is None:
            raise ValueError('Teacher residual scheduling requires MMG on both branches')
        if self.student_mmg.residual_enabled:
            raise ValueError('Teacher residual scheduling requires raw post-GNN student features')
        if not self.teacher_mmg.edge_residual_enabled:
            raise ValueError('Teacher residual scheduling must fuse Object and Edge features')
        self.teacher_mmg.set_context_residual_weight(weight)

    def set_dino_edge_hard_fraction(self, fraction):
        fraction = float(fraction)
        if not math.isfinite(fraction) or not 0. <= fraction <= 1.:
            raise ValueError('DINO hard-edge fraction must be finite and in [0,1]')
        if not self.dino_edge_curriculum_enabled:
            raise ValueError('DINO edge curriculum is not enabled')
        self.dino_edge_hard_fraction = fraction

    def encode(self, head, obj_points, edges, descriptor, batch_ids,
               mmg, obj_mlp, rel_proj, object_encoder,
               object_token_mask=None, edge_token_mask=None,
               object_mask_token=None, edge_mask_token=None,
               endpoint_context_drop=0.0, point_offsets=None,
               object_patch_view=None):
        encoder_points = obj_points
        if (self.topology_masking_mode == 'complementary_tokens'
                and object_token_mask is not None):
            # Hide the object's evidence on BOTH the PointNet and grounded
            # relation paths. Otherwise incident edges reveal its original
            # local geometry/appearance despite replacing its node feature.
            # Centroids remain known positional queries, not shape evidence.
            encoder_points = obj_points.masked_fill(object_token_mask[:, None, None], 0.0)
        relation_kwargs = {}
        if point_offsets is not None:
            relation_kwargs['point_offsets'] = point_offsets
        if self.topology_masking_mode == 'complementary_tokens' and object_token_mask is not None:
            relation_kwargs['object_token_mask'] = object_token_mask
        relation = head(encoder_points, edges, descriptor,
                        endpoint_context_drop=endpoint_context_drop, **relation_kwargs)
        if mmg is None:
            object_pre = relation["object_global"]
            return {"relation": relation["relation"],
                    "pre_relation": relation,
                    "object_pre": object_pre}, relation["anchor_feature"], object_pre

        if (self.topology_masking_mode == 'complementary_tokens'
                and object_token_mask is not None and object_token_mask.any()):
            # Encode visible objects only. Apart from saving activation memory,
            # this prevents hidden point clouds (or dummy zero objects) from
            # influencing visible features through PointNet/MLP BatchNorm.
            visible = ~object_token_mask
            patch_kwargs = ({'patch_view': {key: value[visible]
                             for key, value in object_patch_view.items()}}
                            if object_patch_view is not None else {})
            visible_backbone = object_encoder(obj_points[visible], **patch_kwargs)
            visible_pre = obj_mlp(visible_backbone)
            object_backbone = visible_backbone.new_zeros(
                obj_points.shape[0], visible_backbone.shape[-1])
            object_pre = visible_pre.new_zeros(obj_points.shape[0], visible_pre.shape[-1])
            object_backbone[visible] = visible_backbone
            object_pre[visible] = visible_pre
        else:
            patch_kwargs = ({'patch_view': object_patch_view}
                            if object_patch_view is not None else {})
            object_backbone = object_encoder(encoder_points, **patch_kwargs)
            object_pre = obj_mlp(object_backbone)
        if object_pre.shape[-1] == 501:
            spatial = object_spatial_features(preprocess_object_descriptor(
                descriptor, batch_ids=batch_ids))
            object_pre = torch.cat([object_pre, spatial], dim=-1)
        elif object_pre.shape[-1] == 504:
            spatial = descriptor[:, 3:].clone()
            spatial[:, 6:] = spatial[:, 6:].clamp_min(1e-6).log()
            object_pre = torch.cat([object_pre, spatial], dim=-1)
        if object_pre.shape[-1] != 512:
            raise RuntimeError("MMG expects 512-D object features; got "
                               f"{object_pre.shape[-1]}")
        edge_pre = rel_proj(relation["relation"])
        object_graph_input = object_pre
        edge_graph_input = edge_pre
        if object_token_mask is not None and object_token_mask.any():
            object_graph_input = object_pre.clone()
            object_graph_input[object_token_mask] = object_mask_token.to(
                dtype=object_pre.dtype)
        if edge_token_mask is not None and edge_token_mask.any():
            edge_graph_input = edge_pre.clone()
            edge_graph_input[edge_token_mask] = edge_mask_token.to(
                dtype=edge_pre.dtype)
        mmg_kwargs = {}
        if self.topology_masking_mode == 'complementary_tokens' and (
                object_token_mask is not None or edge_token_mask is not None):
            # Attribute masking keeps the graph intact. All queries receive
            # context and masked edges are updated normally at EVERY layer.
            mmg_kwargs = dict(object_token_mask=object_token_mask,
                              edge_token_mask=edge_token_mask)
        elif edge_token_mask is not None:
            mmg_kwargs = {
                'edge_active_mask': ~edge_token_mask,
                'topology_hops': self.structural_topology_hops,
            }
        want_raw_node = (self.object_jepa_post_only or self.object_raw_dino_weight > 0) and head is self.student_head
        want_raw_edge = (self.edge_raw_dino_weight > 0 or self.direction_raw_axis_dim > 0) and head is self.student_head
        need_student_raw = (
            head is self.student_head
            and (self.raw_vcr_variance_weight > 0.0
                 or self.raw_vcr_covariance_weight > 0.0
                 or self.intra_scene_energy_weight > 0.0))
        need_student_raw_node = head is self.student_head and self.raw_mean_anchor_weight > 0.0
        need_raw_node = want_raw_node or need_student_raw or need_student_raw_node
        need_raw_edge = want_raw_edge or need_student_raw
        if need_raw_node:
            mmg_kwargs['return_raw_node'] = True
        if need_raw_edge:
            mmg_kwargs['return_raw_edge'] = True
        tssa_fusion = self.tssa_teacher_only and head is self.teacher_head and mmg.residual_enabled
        if tssa_fusion:
            mmg.residual_enabled = False
        try:
            mmg_output = mmg(
                object_graph_input, edge_graph_input, edges, batch_ids,
                descriptor[:, :3].clone(), descriptor.clone(), istrain=False,
                **mmg_kwargs)
        finally:
            if tssa_fusion:
                mmg.residual_enabled = True
        object_post, edge_post = mmg_output[:2]
        extra = {}
        if getattr(mmg, '_last_riemannian_stats', None):
            extra['riemannian_stats'] = dict(mmg._last_riemannian_stats)
        if tssa_fusion:
            graphs = amsa.SpectralGraphs(batch_ids, edges)
            object_post, edge_post, stats = tssa.teacher_targets(
                graphs, descriptor[:, :3], object_pre, object_post,
                edge_pre, edge_post, self.tssa_settings)
            extra['tssa_teacher_stats'] = stats
        raw_node = mmg_output[2] if need_raw_node else None
        raw_edge = mmg_output[2 + int(need_raw_node)] if need_raw_edge else None
        if need_student_raw or need_student_raw_node:
            extra['raw_node'] = raw_node
        if need_student_raw:
            extra['raw_edge'] = raw_edge
        if want_raw_node:
            extra['object_post_jepa'] = (mmg.node_residual_norm(raw_node)
                                        if mmg.residual_enabled else raw_node)
        if want_raw_edge:
            extra['edge_post_dino'] = (mmg.edge_residual_norm(raw_edge)
                                      if mmg.residual_enabled and mmg.edge_residual_enabled else raw_edge)
        return {"relation": edge_post, "pre_relation": relation,
                "edge_pre": edge_pre, "object_pre": object_pre,
                "object_backbone": object_backbone, **extra}, \
            relation["anchor_feature"], object_post

    def _encode_student(self, points, edges, descriptor, batch_ids,
                        object_token_mask=None, edge_token_mask=None,
                        point_offsets=None, object_patch_view=None):
        return self.encode(self.student_head, points, edges, descriptor,
                           batch_ids, self.student_mmg, self.student_obj_mlp,
                           self.student_rel_proj, self.student_object,
                           object_token_mask, edge_token_mask,
                           getattr(self, 'object_mask_token', None),
                           getattr(self, 'edge_mask_token', None),
                           self.endpoint_context_drop, point_offsets=point_offsets,
                           object_patch_view=object_patch_view)

    def _encode_teacher(self, points, edges, descriptor, batch_ids,
                        point_offsets=None, object_patch_view=None):
        return self.encode(self.teacher_head, points, edges, descriptor,
                           batch_ids, self.teacher_mmg, self.teacher_obj_mlp,
                           self.teacher_rel_proj, self.teacher_object,
                           point_offsets=point_offsets,
                           object_patch_view=object_patch_view)

    def _tssa_full_view_regularizer(self, graphs, view, edges, descriptor, batch_ids):
        object_pre = view['object_pre'].detach()
        edge_pre = view['edge_pre'].detach()
        descriptor = descriptor.detach()
        mmg = self.student_mmg
        was_training = mmg.training
        # Use inference-mode dropout/normalization while keeping autograd
        # active for shared MMG weights. JEPA still uses its masked forwards.
        mmg.eval()
        try:
            object_post, edge_post = mmg(
                object_pre, edge_pre, edges, batch_ids,
                descriptor[:, :3].clone(), descriptor.clone(), istrain=False)
        finally:
            mmg.train(was_training)
        cosine_loss, stats = tssa.full_view_regularizer(
            graphs, object_pre, object_post, edge_pre, edge_post, self.amsa_rho)
        edge_regularization = cosine_loss.new_zeros(())
        variance_weight = self.tssa_post_edge_variance_weight
        covariance_weight = self.tssa_post_edge_covariance_weight
        if variance_weight > 0. or covariance_weight > 0.:
            normalized = F.normalize(edge_post.float(), dim=-1, eps=1e-6)
            if covariance_weight > 0.:
                variance, covariance = variance_covariance_regularization(normalized)
                edge_regularization = covariance_weight * covariance
                stats['tssa_post_edge_covariance'] = covariance.detach()
            else:
                variance = variance_regularization(normalized)
            if variance_weight > 0.:
                edge_regularization = edge_regularization + variance_weight * variance
                stats['tssa_post_edge_variance'] = variance.detach()
        return cosine_loss, stats, edge_regularization

    @staticmethod
    def _sample_grouped_mask(group_ids, ratio):
        mask = torch.zeros(group_ids.shape[0], dtype=torch.bool,
                           device=group_ids.device)
        if ratio <= 0:
            return mask
        for group_id in group_ids.unique(sorted=True):
            indices = torch.where(group_ids == group_id)[0]
            count = min(max(int(round(len(indices) * ratio)), 1), len(indices))
            chosen = torch.randperm(len(indices), device=indices.device)[:count]
            mask[indices[chosen]] = True
        return mask

    def _sample_complementary_masks(self, edges, batch_ids):
        if self.reliable_context_masking:
            return sample_reliable_masks(
                edges, batch_ids, self.student_object_mask_ratios,
                self.student_edge_mask_ratios, self.min_visible_context_nodes,
                self.min_visible_context_neighbors, self._context_receiver_row())
        groups = batch_ids[:, 0].long()
        object_masks, edge_masks = [], []
        scene_indices = [torch.where(groups == group)[0]
                         for group in groups.unique(sorted=True)]
        for object_ratio, edge_ratio in zip(
                self.student_object_mask_ratios, self.student_edge_mask_ratios):
            node_mask = torch.zeros_like(groups, dtype=torch.bool)
            capacities = [max(len(indices) - self.min_visible_context_nodes, 0)
                          for indices in scene_indices]
            counts = [min(math.floor(len(indices) * object_ratio), capacity)
                      for indices, capacity in zip(scene_indices, capacities)]
            target = min(int(round(groups.numel() * object_ratio)), sum(capacities))
            remaining = target - sum(counts)
            # Balanced rounding avoids masking only 4/9 (=44%) when many
            # scenes have nine nodes. Match the batch budget to within one
            # node, while keeping one visible context node in every scene.
            while remaining > 0:
                order = torch.randperm(len(scene_indices)).tolist()
                candidates = [i for i in order if counts[i] < capacities[i]]
                candidates.sort(key=lambda i: len(scene_indices[i]) * object_ratio - counts[i],
                                reverse=True)
                for index in candidates[:remaining]:
                    counts[index] += 1
                    remaining -= 1
            for indices, count in zip(scene_indices, counts):
                if count > 0:
                    chosen = torch.randperm(len(indices), device=indices.device)[:count]
                    node_mask[indices[chosen]] = True
            if self.min_visible_context_neighbors:
                # Preserve actual visible neighbors for every masked query.
                # This only inspects topology, never labels or hidden features.
                for query in torch.where(node_mask)[0].tolist():
                    if not node_mask[query]:
                        continue
                    neighbors = torch.unique(torch.cat((
                        edges[1, edges[0] == query], edges[0, edges[1] == query])))
                    required = self.min_visible_context_neighbors
                    if len(neighbors) < required:
                        node_mask[query] = False
                        continue
                    deficit = required - int((~node_mask[neighbors]).sum())
                    if deficit > 0:
                        candidates = neighbors[node_mask[neighbors]]
                        choice = torch.randperm(len(candidates), device=edges.device)[:deficit]
                        node_mask[candidates[choice]] = False
            object_masks.append(node_mask)
            # Reverse directions are one mask group; no connectivity repair
            # is needed because masked edges continue to transmit messages.
            edge_masks.append(self._sample_topology_block_mask(
                edges, batch_ids, edge_ratio, self.structural_target_blocks))
        return object_masks[0], object_masks[1], edge_masks[0], edge_masks[1]

    def _context_receiver_row(self):
        flows = {layer.index_get.flow for layer in self.student_mmg.gcn_3ds}
        if len(flows) != 1 or not flows.issubset({'target_to_source', 'source_to_target'}):
            raise ValueError('Reliable masking requires one consistent GNN message flow')
        return 0 if flows == {'target_to_source'} else 1

    @staticmethod
    def _sample_local_edge_mask(descriptor, edges, batch_ids, k,
                                drop_ratio):
        """Keep a bounded, stochastic ego-topology for every source node.

        True denotes a hidden edge.  Selection is local by metric distance and
        then independently thinned in each student view. At least one outgoing
        edge per non-isolated node is retained.
        """
        src, dst = edges[0].long(), edges[1].long()
        active = torch.zeros(src.shape[0], dtype=torch.bool, device=src.device)
        centers = descriptor[:, :3]
        for node in src.unique(sorted=True):
            incident = torch.where(src == node)[0]
            if not len(incident):
                continue
            distance = torch.linalg.vector_norm(
                centers[dst[incident]] - centers[node], dim=-1)
            keep_count = min(max(int(k), 1), len(incident))
            nearest = incident[distance.topk(
                keep_count, largest=False).indices]
            keep = torch.rand(keep_count, device=src.device) >= drop_ratio
            keep[0] = True
            active[nearest[keep]] = True
        # Cover nodes that occur only as destinations so self-attention does
        # not silently reduce them to isolated self tokens.
        covered = torch.zeros(descriptor.shape[0], dtype=torch.bool,
                              device=src.device)
        if active.any():
            covered[src[active]] = True
            covered[dst[active]] = True
        for node in torch.where(~covered)[0]:
            incident = torch.where((src == node) | (dst == node))[0]
            if len(incident):
                distance = torch.linalg.vector_norm(
                    centers[dst[incident]] - centers[src[incident]], dim=-1)
                active[incident[distance.argmin()]] = True
        return ~active

    @staticmethod
    def _sample_topology_block_mask(edges, batch_ids, drop_ratio,
                                    target_blocks):
        """Hide connected ego-edge blocks rather than independent edges.

        Reverse directions are represented by one undirected group, so adding
        a target relation also hides its trivial reverse shortcut. Each block
        grows from a random center through incident relation groups. The final
        node-visibility repair remains handled by
        ``_include_reverse_edges_and_keep_nodes``.
        """
        mask = torch.zeros(edges.shape[1], dtype=torch.bool,
                           device=edges.device)
        if drop_ratio <= 0 or edges.numel() == 0:
            return mask
        src, dst = edges[0].long(), edges[1].long()
        node_scenes = (batch_ids[:, 0].long() if batch_ids.ndim > 1
                       else batch_ids.long())
        for scene in node_scenes.unique(sorted=True):
            scene_nodes = torch.where(node_scenes == scene)[0]
            scene_node_set = set(scene_nodes.detach().cpu().tolist())
            scene_edge_ids = torch.where(
                (node_scenes[src] == scene) & (node_scenes[dst] == scene))[0]
            if scene_edge_ids.numel() == 0:
                continue
            target_count = max(
                1, int(round(scene_edge_ids.numel() * float(drop_ratio))))

            edge_groups = {}
            adjacency = {node: [] for node in scene_node_set}
            for edge_id in scene_edge_ids.detach().cpu().tolist():
                source = int(src[edge_id])
                target = int(dst[edge_id])
                key = (min(source, target), max(source, target))
                if key not in edge_groups:
                    edge_groups[key] = []
                    adjacency[source].append(key)
                    if target != source:
                        adjacency[target].append(key)
                edge_groups[key].append(edge_id)

            node_order = scene_nodes[torch.randperm(
                scene_nodes.numel(), device=scene_nodes.device)]
            block_count = min(int(target_blocks), node_order.numel())
            frontiers = [[int(node_order[index])] for index in range(block_count)]
            visited = [set() for _ in range(block_count)]
            selected = set()
            selected_count = 0

            while selected_count < target_count:
                progressed = False
                for block_index in range(block_count):
                    frontier = frontiers[block_index]
                    while frontier and frontier[0] in visited[block_index]:
                        frontier.pop(0)
                    if not frontier:
                        continue
                    node = frontier.pop(0)
                    visited[block_index].add(node)
                    candidates = [key for key in adjacency.get(node, ())
                                  if key not in selected]
                    if candidates:
                        permutation = torch.randperm(len(candidates)).tolist()
                        candidates = [candidates[index] for index in permutation]
                    for key in candidates:
                        if selected_count >= target_count:
                            break
                        selected.add(key)
                        group_edges = edge_groups[key]
                        mask[group_edges] = True
                        selected_count += len(group_edges)
                        source, target = key
                        if source not in visited[block_index]:
                            frontier.append(source)
                        if target not in visited[block_index]:
                            frontier.append(target)
                        progressed = True
                if progressed:
                    continue
                # Disconnected components are valid additional local blocks.
                remaining = [key for key in edge_groups if key not in selected]
                if not remaining:
                    break
                key = remaining[int(torch.randint(
                    len(remaining), (1,), device=edges.device))]
                block_index = len(selected) % block_count
                frontiers[block_index].extend(key)
        return mask

    def _masked_edge_geometry(self, geometry):
        if self.masked_edge_geometry_mode == 'none':
            return geometry[..., :0]
        if self.masked_edge_geometry_mode == 'relative_pose_7d':
            # pair_geometry layout: normalized delta (3), unit direction (3),
            # log distance (1), then size/std/gap/overlap shortcuts (12).
            return geometry[..., :7]
        return geometry

    @staticmethod
    def _include_reverse_edges_and_keep_nodes(mask, edges, num_nodes):
        """Hide reverse-edge shortcuts while retaining one edge per node."""
        if mask is None or not mask.any() or edges.numel() == 0:
            return mask
        src, dst = edges[0].long(), edges[1].long()
        result = mask.clone()
        src_list = src.detach().cpu().tolist()
        dst_list = dst.detach().cpu().tolist()
        edge_lookup = {}
        for index, (source, target) in enumerate(zip(src_list, dst_list)):
            edge_lookup.setdefault((source, target), []).append(index)
        for index in torch.where(mask)[0].detach().cpu().tolist():
            for reverse in edge_lookup.get(
                    (dst_list[index], src_list[index]), ()):
                result[reverse] = True

        active = ~result
        for node in range(int(num_nodes)):
            incident = torch.where((src == node) | (dst == node))[0]
            if incident.numel() == 0 or active[incident].any():
                continue
            restore = int(incident[0])
            result[restore] = False
            for reverse in edge_lookup.get(
                    (dst_list[restore], src_list[restore]), ()):
                result[reverse] = False
            active = ~result
        return result

    @torch.no_grad()
    def _teacher_dino_probs(self, logits, center):
        if self.dino_teacher_norm == 'sinkhorn':
            return sinkhorn_knopp_teacher(
                logits, self.teacher_temperature, self.dino_sinkhorn_iters)
        return sharpen_center(logits, center, self.teacher_temperature)

    def _dino_pair(self, student1, student2, teacher1, teacher2,
                   student_projector, teacher_projector,
                   student_proto, teacher_proto, center,
                   valid1=None, valid2=None, auxiliary_students=None):
        s1, s2 = student_projector(student1), student_projector(student2)
        valid1 = (torch.ones(s1.shape[0], dtype=torch.bool, device=s1.device)
                  if valid1 is None else valid1)
        valid2 = (torch.ones(s2.shape[0], dtype=torch.bool, device=s2.device)
                  if valid2 is None else valid2)
        if self.dino_visible_pairs_only:
            common = valid1 & valid2
            valid1, valid2 = common, common
        with torch.no_grad():
            t1, t2 = teacher_projector(teacher1), teacher_projector(teacher2)
            teacher_logits1 = teacher_proto(t1).float()
            teacher_logits2 = teacher_proto(t2).float()
            if self.dino_teacher_norm == 'sinkhorn':
                p1 = teacher_logits1.new_zeros(teacher_logits1.shape)
                p2 = teacher_logits2.new_zeros(teacher_logits2.shape)
                if valid2.any():
                    p1[valid2] = sinkhorn_knopp_teacher(
                        teacher_logits1[valid2], self.teacher_temperature,
                        self.dino_sinkhorn_iters)
                if valid1.any():
                    p2[valid1] = sinkhorn_knopp_teacher(
                        teacher_logits2[valid1], self.teacher_temperature,
                        self.dino_sinkhorn_iters)
            else:
                p1 = sharpen_center(teacher_logits1, center, self.teacher_temperature)
                p2 = sharpen_center(teacher_logits2, center, self.teacher_temperature)
        terms, selected_targets = [], []
        if valid1.any():
            terms.append(distillation_cross_entropy(
                student_proto(s1[valid1]).float() / self.student_temperature, p2[valid1]))
            selected_targets.append(teacher_logits2[valid1])
        if valid2.any():
            terms.append(distillation_cross_entropy(
                student_proto(s2[valid2]).float() / self.student_temperature, p1[valid2]))
            selected_targets.append(teacher_logits1[valid2])
        loss = (torch.stack(terms).mean() if terms else (s1.sum() + s2.sum()) * 0.)
        if self.dino_visible_pairs_only:
            # Update the DINO center only from teacher targets actually used.
            center_logits = (torch.cat(selected_targets, dim=0).detach()
                             if selected_targets else center.new_empty((0, center.shape[-1])))
        else:
            center_logits = torch.cat((teacher_logits1, teacher_logits2), dim=0).detach()
        result = (loss, s1, s2, center_logits)
        if auxiliary_students is not None:
            # The same projector/prototypes, targets, masks and temperatures;
            # only the student's input omits the extra pre-GNN residual.
            a1, a2 = (student_projector(x) for x in auxiliary_students)
            auxiliary_terms = []
            if valid1.any():
                auxiliary_terms.append(distillation_cross_entropy(
                    student_proto(a1[valid1]).float() / self.student_temperature, p2[valid1]))
            if valid2.any():
                auxiliary_terms.append(distillation_cross_entropy(
                    student_proto(a2[valid2]).float() / self.student_temperature, p1[valid2]))
            auxiliary_loss = (torch.stack(auxiliary_terms).mean() if auxiliary_terms
                              else (a1.sum() + a2.sum()) * 0.)
            result += (auxiliary_loss,)
        return result

    def _cross_view_pair(self, student1, student2, teacher1, teacher2,
                         student_projector, teacher_projector,
                         student_proto, teacher_proto, center,
                         valid1=None, valid2=None, barlow_projector=None,
                         enabled=True, auxiliary_students=None):
        """Select DINO distillation or symmetric student/student Barlow Twins.

        Barlow uses only correspondences visible in BOTH student graphs. EMA
        teacher projectors remain available as clean JEPA targets, but neither
        teacher probabilities nor prototype balancing train this branch.
        """
        if self.cross_view_alignment == 'none' or not enabled:
            # Keep the implementation available without executing its heads,
            # BN statistics, correlation matrices, or distillation branches.
            zero = student1.new_zeros(())
            return (zero, F.normalize(student1, dim=-1),
                    F.normalize(student2, dim=-1),
                    center.new_empty((0, center.shape[-1])),
                    {'on_diag': zero, 'off_diag': zero, 'samples': zero, 'teacher_entropy': zero})
        if self.cross_view_alignment == 'dino':
            result = self._dino_pair(
                student1, student2, teacher1, teacher2,
                student_projector, teacher_projector,
                student_proto, teacher_proto, center, valid1, valid2,
                auxiliary_students=auxiliary_students)
            zero = student1.new_zeros(())
            count = result[3].new_tensor(result[3].shape[0] / 2.)
            with torch.no_grad():
                probabilities = self._teacher_dino_probs(result[3], center)
                entropy = (-(probabilities * probabilities.clamp_min(1e-8).log()).sum(-1).mean()
                           if probabilities.shape[0] else zero)
            diagnostics = {'on_diag': zero, 'off_diag': zero,
                           'samples': count, 'teacher_entropy': entropy}
            if auxiliary_students is not None:
                diagnostics['auxiliary_loss'] = result[4]
            return (*result[:4], diagnostics)

        s1, s2 = student_projector(student1), student_projector(student2)
        valid = torch.ones(s1.shape[0], dtype=torch.bool, device=s1.device)
        if valid1 is not None:
            valid = valid & valid1
        if valid2 is not None:
            valid = valid & valid2
        if self.barlow_implementation == 'mvil_sg':
            # Filter BEFORE the BN projector: hidden edges must not affect
            # visible-pair batch statistics, projections or gradients.
            b1, b2 = ((s1[valid], s2[valid]) if barlow_projector is None else
                      (barlow_projector(student1[valid]), barlow_projector(student2[valid])))
            loss, on_diag, off_diag = mvil_sg_barlow_twins_loss(
                b1, b2, self.barlow_redundancy_lambda)
        else:
            b1, b2 = ((s1, s2) if barlow_projector is None else
                      (barlow_projector(student1), barlow_projector(student2)))
            loss, on_diag, off_diag = barlow_twins_loss(
                b1[valid], b2[valid], self.barlow_redundancy_lambda)
        # Normalize the conventional summed objective by projection dimension
        # does not overwhelm the O(1) JEPA cosine terms at initialization.
        if self.barlow_normalize_by_dim:
            loss = loss / b1.shape[-1]
        diagnostics = {
            'on_diag': on_diag.detach(),
            'off_diag': off_diag.detach(),
            'samples': valid.sum().to(s1.dtype).detach(),
        }
        return loss, s1, s2, center.new_empty((0, center.shape[-1])), diagnostics

    @torch.no_grad()
    def _maybe_initialize_object_semantic_prototypes(self, teacher_pre):
        """Initialize raw-space prototypes from cross-scene teacher objects.

        Random cosine weights can partition the pre-MMG space arbitrarily.
        Collecting clean EMA features first and using farthest-point sampling
        makes every initial prototype an actual, diverse object exemplar.
        """
        if (self.student_object_semantic_proto is None
                or bool(self.object_semantic_initialized)):
            return True
        features = F.normalize(teacher_pre.detach(), dim=-1)
        count = int(self.object_semantic_init_count.item())
        remaining = self.object_semantic_init_bank.shape[0] - count
        take = min(remaining, features.shape[0])
        if take:
            self.object_semantic_init_bank[count:count + take].copy_(
                features[:take])
            count += take
            self.object_semantic_init_count.fill_(count)
        if count < self.object_semantic_init_bank.shape[0]:
            return False

        bank = F.normalize(self.object_semantic_init_bank, dim=-1)
        prototype_count = self.student_object_semantic_proto.weight.shape[0]
        selected = torch.empty(
            prototype_count, device=bank.device, dtype=torch.long)
        # Deterministic feature-space FPS: the first exemplar is fixed, then
        # each prototype maximizes distance to the selected set.
        selected[0] = 0
        max_similarity = bank @ bank[0]
        for index in range(1, prototype_count):
            next_index = max_similarity.argmin()
            selected[index] = next_index
            max_similarity = torch.maximum(
                max_similarity, bank @ bank[next_index])
        prototypes = bank[selected]
        self.student_object_semantic_proto.weight.copy_(prototypes)
        self.teacher_object_semantic_proto.weight.copy_(prototypes)
        self.object_semantic_group_center.zero_()
        self.object_semantic_initialized.fill_(True)
        return True

    def _object_semantic_group_loss(self, student_post1, student_post2,
                                    teacher_pre1, teacher_pre2):
        """Distill confident teacher-pre groups into raw post-MMG objects."""
        zero = student_post1.new_zeros(())
        empty_logits = student_post1.new_zeros(
            (0, self.object_center.shape[-1]))
        stats = {
            'initialized': zero,
            'eligible_fraction': zero,
            'teacher_entropy': zero,
            'teacher_margin': zero,
            'prototype_entropy': zero,
            'prototype_active': zero,
        }
        if self.student_object_semantic_proto is None:
            return zero, empty_logits, None, None, stats

        clean_teacher_pre = 0.5 * (teacher_pre1 + teacher_pre2)
        if not self._maybe_initialize_object_semantic_prototypes(
                clean_teacher_pre):
            return zero, empty_logits, None, None, stats

        student_logits1 = self.student_object_semantic_proto(student_post1)
        student_logits2 = self.student_object_semantic_proto(student_post2)
        with torch.no_grad():
            teacher_logits1 = self.teacher_object_semantic_proto(teacher_pre1)
            teacher_logits2 = self.teacher_object_semantic_proto(teacher_pre2)
            probability1 = sharpen_center(
                teacher_logits1, self.object_semantic_group_center,
                self.teacher_temperature)
            probability2 = sharpen_center(
                teacher_logits2, self.object_semantic_group_center,
                self.teacher_temperature)
            target = 0.5 * (probability1 + probability2)
            target = target / target.sum(-1, keepdim=True).clamp_min(1e-8)
            normalized_entropy = -(target * target.clamp_min(1e-8).log()) \
                .sum(-1) / math.log(target.shape[-1])
            top2 = target.topk(2, dim=-1).values
            margin = top2[:, 0] - top2[:, 1]
            view_agreement = probability1.argmax(-1).eq(
                probability2.argmax(-1))
            eligible = (view_agreement
                        & (normalized_entropy
                           <= self.object_semantic_group_max_entropy)
                        & (margin
                           >= self.object_semantic_group_min_margin))
            minimum = max(1, int(math.ceil(
                target.shape[0] * self.object_semantic_group_min_keep)))
            if int(eligible.sum()) < minimum:
                # Keep the most reliable relative assignments so the route
                # starts without relaxing the configured absolute thresholds.
                reliability = (1.0 - normalized_entropy) + margin
                reliability = reliability.masked_fill(~view_agreement, -1e9)
                fallback = reliability.topk(
                    min(minimum, target.shape[0])).indices
                eligible[fallback] = True
            confidence = ((1.0 - normalized_entropy) + margin).clamp_min(1e-3)

        per_object1 = -(target.detach() * F.log_softmax(
            student_logits1 / self.student_temperature, dim=-1)).sum(-1)
        per_object2 = -(target.detach() * F.log_softmax(
            student_logits2 / self.student_temperature, dim=-1)).sum(-1)
        selected_weight = confidence[eligible]
        loss = (0.5 * (per_object1[eligible] + per_object2[eligible])
                * selected_weight).sum() / selected_weight.sum().clamp_min(1e-6)
        teacher_logits = torch.cat(
            (teacher_logits1, teacher_logits2), dim=0).detach()
        proto_entropy, proto_active = prototype_usage(
            teacher_logits, self.teacher_temperature,
            self.object_semantic_group_center)
        stats = {
            'initialized': zero.new_ones(()),
            'eligible_fraction': eligible.float().mean().detach(),
            'teacher_entropy': normalized_entropy.mean().detach(),
            'teacher_margin': margin.mean().detach(),
            'prototype_entropy': proto_entropy.detach(),
            'prototype_active': proto_active.detach(),
        }
        return loss, teacher_logits, student_logits1, student_logits2, stats

    def edge_invariant_input(self, edge):
        """Return the transferable raw invariant channel block."""
        if self.direction_raw_axis_dim > 0 and self.edge_equivariant_dim == 0:
            return edge[..., 2 * self.direction_raw_axis_dim:]
        return edge[..., :self.edge_invariant_dim]

    def edge_equivariant_input(self, edge):
        """Return the transferable raw SO(2) vector-channel block."""
        if self.edge_equivariant_dim <= 0:
            return edge
        return edge[..., self.edge_invariant_dim:]

    def _raw_edge_equivariance(self, edge1, edge2, delta_angle, valid):
        """Known-rotation alignment over pairs of raw MMG edge channels."""
        if self.edge_equivariant_dim <= 0 or not valid.any():
            return edge1.new_zeros(()), edge1.new_zeros(())
        vectors1 = self.edge_equivariant_input(edge1).reshape(
            edge1.shape[0], -1, 2)
        vectors2 = self.edge_equivariant_input(edge2).reshape(
            edge2.shape[0], -1, 2)
        expected2 = rotate_xy(vectors1, delta_angle)
        cosine = (F.normalize(vectors2[valid], dim=-1)
                  * F.normalize(expected2[valid], dim=-1)).sum(-1)
        loss = (1.0 - cosine).mean()
        angle_deg = torch.acos(cosine.detach().clamp(-1.0, 1.0)).mean() \
            * (180.0 / math.pi)
        return loss, angle_deg

    @torch.no_grad()
    def _update_object_neighbor_bank(self, keys, scene_keys, object_uids):
        """Upsert one EMA teacher key per stable object identity."""
        if self.object_neighbor_weight <= 0 or keys.numel() == 0:
            return
        keys = F.normalize(keys.detach(), dim=-1)
        scene_keys = scene_keys.detach().to(
            device=keys.device, dtype=torch.long).reshape(-1)
        object_uids = object_uids.detach().to(
            device=keys.device, dtype=torch.long).reshape(-1)
        if not (keys.shape[0] == scene_keys.shape[0] == object_uids.shape[0]):
            raise ValueError('neighbor keys, scenes and UIDs must align')
        if keys.shape[0] > self.object_neighbor_bank_size:
            keys = keys[-self.object_neighbor_bank_size:]
            scene_keys = scene_keys[-self.object_neighbor_bank_size:]
            object_uids = object_uids[-self.object_neighbor_bank_size:]

        step = int(self.object_neighbor_bank_step.item())
        ptr = int(self.object_neighbor_bank_ptr.item())
        valid = self.object_neighbor_valid_bank
        matches = object_uids[:, None].eq(
            self.object_neighbor_uid_bank[None, :]) & valid[None, :]
        existing_rows = torch.nonzero(
            matches.any(dim=1), as_tuple=False).flatten()
        if existing_rows.numel():
            existing_slots = matches[existing_rows].long().argmax(dim=1)
            updated = (self.object_neighbor_bank_momentum
                       * self.object_neighbor_key_bank[existing_slots]
                       + (1.0 - self.object_neighbor_bank_momentum)
                       * keys[existing_rows])
            self.object_neighbor_key_bank[existing_slots] = F.normalize(
                updated, dim=-1)
            self.object_neighbor_scene_bank[existing_slots] = scene_keys[
                existing_rows]
            self.object_neighbor_last_update[existing_slots] = step

        new_rows = torch.nonzero(
            ~matches.any(dim=1), as_tuple=False).flatten()
        new_count = int(new_rows.numel())
        if new_count:
            new_slots = (torch.arange(new_count, device=keys.device) + ptr) \
                % self.object_neighbor_bank_size
            self.object_neighbor_key_bank[new_slots] = keys[new_rows]
            self.object_neighbor_scene_bank[new_slots] = scene_keys[new_rows]
            self.object_neighbor_uid_bank[new_slots] = object_uids[new_rows]
            self.object_neighbor_last_update[new_slots] = step
            self.object_neighbor_valid_bank[new_slots] = True
            ptr = (ptr + new_count) % self.object_neighbor_bank_size
        self.object_neighbor_bank_ptr.fill_(ptr)
        self.object_neighbor_bank_step.add_(1)

    def _object_relational_neighbor_loss(
            self, student_post1, student_post2, teacher_pre1, teacher_pre2,
            scene_keys, enabled=True):
        """Match the teacher's soft cross-scene topology in raw MMG space."""
        zero = student_post1.new_zeros(())
        stats = {
            'eligible_fraction': zero,
            'top1_agreement': zero,
            'teacher_entropy': zero,
            'teacher_view_jsd': zero,
            'top1_similarity': zero,
            'bank_fill': zero,
            'fresh_bank_fill': zero,
        }
        if self.object_neighbor_weight <= 0:
            return zero, stats
        if scene_keys is None:
            raise ValueError(
                'object_scene_keys are required when object neighbour '
                'distillation is enabled')
        scene_keys = scene_keys.to(
            device=student_post1.device, dtype=torch.long).reshape(-1)
        if scene_keys.shape[0] != teacher_pre1.shape[0]:
            raise ValueError('object_scene_keys must contain one key per object')

        valid_bank = self.object_neighbor_valid_bank
        stats['bank_fill'] = valid_bank.float().mean()
        age = (self.object_neighbor_bank_step
               - self.object_neighbor_last_update)
        fresh_bank = valid_bank & age.le(self.object_neighbor_max_age)
        bank_count = int(fresh_bank.sum().item())
        stats['fresh_bank_fill'] = fresh_bank.float().mean()
        if not enabled:
            return zero, stats
        if bank_count < self.object_neighbor_min_bank:
            return zero, stats

        bank_keys = self.object_neighbor_key_bank[fresh_bank]
        bank_scenes = self.object_neighbor_scene_bank[fresh_bank]
        teacher1 = F.normalize(teacher_pre1.detach(), dim=-1)
        teacher2 = F.normalize(teacher_pre2.detach(), dim=-1)
        similarity1 = teacher1 @ bank_keys.t()
        similarity2 = teacher2 @ bank_keys.t()
        cross_scene = scene_keys[:, None].ne(bank_scenes[None, :])
        similarity1 = similarity1.masked_fill(~cross_scene, -torch.inf)
        similarity2 = similarity2.masked_fill(~cross_scene, -torch.inf)
        similarities = 0.5 * (similarity1 + similarity2)
        k = min(self.object_neighbor_topk, bank_count)
        top_similarity, top_index = similarities.topk(k, dim=1)
        finite = torch.isfinite(top_similarity).all(dim=1)
        if not finite.any():
            return zero, stats

        selected_similarity1 = torch.gather(similarity1, 1, top_index)
        selected_similarity2 = torch.gather(similarity2, 1, top_index)
        probability1 = F.softmax(
            selected_similarity1
            / self.object_neighbor_teacher_temperature, dim=1)
        probability2 = F.softmax(
            selected_similarity2
            / self.object_neighbor_teacher_temperature, dim=1)
        teacher_probability = 0.5 * (probability1 + probability2)
        log_k = math.log(max(k, 2))
        entropy = -(teacher_probability * teacher_probability.clamp_min(
            1e-8).log()).sum(dim=1) / log_k
        mixture = teacher_probability
        view_jsd = 0.5 * (
            (probability1 * (probability1.clamp_min(1e-8).log()
                             - mixture.clamp_min(1e-8).log())).sum(dim=1)
            + (probability2 * (probability2.clamp_min(1e-8).log()
                               - mixture.clamp_min(1e-8).log())).sum(dim=1))
        top1_agreement = selected_similarity1.argmax(dim=1).eq(
            selected_similarity2.argmax(dim=1))
        eligible = (finite & top1_agreement
                    & entropy.le(self.object_neighbor_max_entropy)
                    & view_jsd.le(self.object_neighbor_max_view_jsd))
        stats['eligible_fraction'] = eligible.float().mean()
        stats['top1_agreement'] = top1_agreement.float().mean()
        stats['teacher_entropy'] = entropy[finite].mean()
        stats['teacher_view_jsd'] = view_jsd[finite].mean()
        stats['top1_similarity'] = top_similarity[finite, 0].mean()
        if not eligible.any():
            return zero, stats

        selected_bank = bank_keys[top_index[eligible]]
        student1_logits = torch.einsum(
            'nd,nkd->nk', F.normalize(student_post1[eligible], dim=-1),
            selected_bank) / self.object_neighbor_student_temperature
        student2_logits = torch.einsum(
            'nd,nkd->nk', F.normalize(student_post2[eligible], dim=-1),
            selected_bank) / self.object_neighbor_student_temperature
        target = teacher_probability[eligible].detach()
        kl1 = F.kl_div(F.log_softmax(student1_logits, dim=1), target,
                       reduction='none').sum(dim=1)
        kl2 = F.kl_div(F.log_softmax(student2_logits, dim=1), target,
                       reduction='none').sum(dim=1)
        confidence = ((1.0 - entropy[eligible])
                      * torch.exp(-view_jsd[eligible]
                                  / self.object_neighbor_max_view_jsd))
        loss_per_object = 0.5 * (kl1 + kl2)
        loss = (loss_per_object * confidence).sum() \
            / confidence.sum().clamp_min(1e-6)
        return loss, stats

    def loss_views(self, view1, view2, angle1, angle2, edges,
                   descriptor1, descriptor2, batch_ids,
                   teacher_view1=None, teacher_view2=None,
                   teacher_descriptor1=None, teacher_descriptor2=None,
                   object_scene_keys=None, object_uids=None,
                   object_neighbor_enabled=True, weights=None,
                   student_point_offsets1=None, student_point_offsets2=None,
                   teacher_point_offsets1=None, teacher_point_offsets2=None,
                   student_patch_view1=None, student_patch_view2=None,
                   teacher_patch_view1=None, teacher_patch_view2=None,
                   **_deprecated):
        """Compute post-MMG alignment and disentangled direction objectives."""
        if self.direction_target_mode == 'bbox_multilabel' and (
                teacher_view1 is None or teacher_view2 is None):
            raise ValueError('Reliable bbox direction targets require explicit complete teacher views')
        teacher_view1 = view1 if teacher_view1 is None else teacher_view1
        teacher_view2 = view2 if teacher_view2 is None else teacher_view2
        teacher_descriptor1 = (descriptor1 if teacher_descriptor1 is None
                               else teacher_descriptor1)
        teacher_descriptor2 = (descriptor2 if teacher_descriptor2 is None
                               else teacher_descriptor2)
        weights = weights or {}

        src, dst = edges[0].long(), edges[1].long()
        object_mask1 = object_mask2 = edge_mask1 = edge_mask2 = None
        if self.topology_masking_mode == 'complementary_tokens':
            object_mask1, object_mask2, edge_mask1, edge_mask2 = self._sample_complementary_masks(
                edges, batch_ids)
        elif self.structural_edge_drop_ratio > 0:
            if self.structural_mask_mode == 'ego_blocks':
                edge_mask1 = self._sample_topology_block_mask(
                    edges, batch_ids, self.structural_edge_drop_ratio,
                    self.structural_target_blocks)
                edge_mask2 = self._sample_topology_block_mask(
                    edges, batch_ids, self.structural_edge_drop_ratio,
                    self.structural_target_blocks)
            elif self.structural_topology_k > 0:
                edge_mask1 = self._sample_local_edge_mask(
                    descriptor1, edges, batch_ids, self.structural_topology_k,
                    self.structural_edge_drop_ratio)
                edge_mask2 = self._sample_local_edge_mask(
                    descriptor2, edges, batch_ids, self.structural_topology_k,
                    self.structural_edge_drop_ratio)
            else:
                object_groups = batch_ids[:, 0].long()
                edge_groups = object_groups[src]
                edge_mask1 = self._sample_grouped_mask(
                    edge_groups, self.structural_edge_drop_ratio)
                edge_mask2 = self._sample_grouped_mask(
                    edge_groups, self.structural_edge_drop_ratio)
            if self.paired_edge_masking:
                edge_mask1 = self._include_reverse_edges_and_keep_nodes(
                    edge_mask1, edges, descriptor1.shape[0])
                edge_mask2 = self._include_reverse_edges_and_keep_nodes(
                    edge_mask2, edges, descriptor2.shape[0])

        edge1, _, object1 = self._encode_student(
            view1, edges, descriptor1, batch_ids, object_mask1, edge_mask1,
            point_offsets=student_point_offsets1, object_patch_view=student_patch_view1)
        edge2, _, object2 = self._encode_student(
            view2, edges, descriptor2, batch_ids, object_mask2, edge_mask2,
            point_offsets=student_point_offsets2, object_patch_view=student_patch_view2)
        with torch.no_grad():
            edge1t, _, object1t = self._encode_teacher(
                teacher_view1, edges, teacher_descriptor1, batch_ids,
                point_offsets=teacher_point_offsets1,
                object_patch_view=teacher_patch_view1)
            if (teacher_view2 is teacher_view1
                    and teacher_descriptor2 is teacher_descriptor1
                    and teacher_point_offsets2 is teacher_point_offsets1):
                # A shared canonical global view supplies BOTH JEPA targets.
                edge2t, object2t = edge1t, object1t
            else:
                edge2t, _, object2t = self._encode_teacher(
                    teacher_view2, edges, teacher_descriptor2, batch_ids,
                    point_offsets=teacher_point_offsets2,
                    object_patch_view=teacher_patch_view2)

        object_valid1 = (torch.ones(object1.shape[0], dtype=torch.bool,
                                    device=object1.device)
                         if object_mask1 is None else ~object_mask1)
        object_valid2 = (torch.ones(object2.shape[0], dtype=torch.bool,
                                    device=object2.device)
                         if object_mask2 is None else ~object_mask2)
        edge_valid1 = (torch.ones(src.shape[0], dtype=torch.bool,
                                  device=src.device)
                       if edge_mask1 is None else ~edge_mask1)
        edge_valid2 = (torch.ones(src.shape[0], dtype=torch.bool,
                                  device=src.device)
                       if edge_mask2 is None else ~edge_mask2)
        triplet_valid1 = edge_valid1 & object_valid1[src] & object_valid1[dst]
        triplet_valid2 = edge_valid2 & object_valid2[src] & object_valid2[dst]

        amsa_stats = {}
        if self.tssa_teacher_only:
            amsa_stats.update(edge1t['tssa_teacher_stats'])
            amsa_stats.update(tssa.summarize_diagnostics(amsa_stats))
        if self.amsa_rho is not None:
            graphs = amsa.SpectralGraphs(batch_ids, edges)
            if self.tssa_settings is None:
                teacher_targets, teacher_settings = amsa.teacher_targets, self.amsa_rho
            else:
                teacher_targets, teacher_settings = tssa.teacher_targets, self.tssa_settings
            object1t_target, edge1t_target, teacher_stats = teacher_targets(
                graphs, teacher_descriptor1[:, :3], edge1t['object_pre'],
                object1t, edge1t['edge_pre'], edge1t['relation'], teacher_settings)
            if edge2t is edge1t:
                object2t_target, edge2t_target = object1t_target, edge1t_target
                amsa_stats.update(teacher_stats)
            else:
                object2t_target, edge2t_target, teacher_stats2 = teacher_targets(
                    graphs, teacher_descriptor2[:, :3], edge2t['object_pre'],
                    object2t, edge2t['edge_pre'], edge2t['relation'], teacher_settings)
                amsa_stats.update({key: .5 * (value + teacher_stats2[key])
                                   for key, value in teacher_stats.items()})
            if self.tssa_full_view_cosine:
                spectral_loss, full_view_stats, full_edge_regularization = self._tssa_full_view_regularizer(
                    graphs, edge1, edges, descriptor1, batch_ids)
                amsa_stats.update(full_view_stats)
            else:
                spectral1, stats1 = amsa.student_regularizer(
                    graphs, descriptor1[:, :3], edge1['object_pre'], object1,
                    edge1['edge_pre'], edge1['relation'], object_valid1, edge_valid1, self.amsa_rho)
                spectral2, stats2 = amsa.student_regularizer(
                    graphs, descriptor2[:, :3], edge2['object_pre'], object2,
                    edge2['edge_pre'], edge2['relation'], object_valid2, edge_valid2, self.amsa_rho)
                spectral_loss = .5 * (spectral1 + spectral2)
                amsa_stats.update({key: .5 * (value + stats2[key])
                                   for key, value in stats1.items()})
            if self.tssa_settings is None:
                amsa_stats['amsa_spectral_loss'] = spectral_loss.detach()
            else:
                amsa_stats['tssa_spectral_loss'] = spectral_loss.detach()
                amsa_stats.update(tssa.summarize_diagnostics(amsa_stats))
            student_obj1, student_obj2 = map(amsa.feature_layer_norm, (object1, object2))
            student_rel1, student_rel2 = map(
                amsa.feature_layer_norm, (edge1['relation'], edge2['relation']))
        else:
            object1t_target, object2t_target = object1t, object2t
            edge1t_target, edge2t_target = edge1t['relation'], edge2t['relation']
            student_obj1, student_obj2 = object1, object2
            student_rel1, student_rel2 = edge1['relation'], edge2['relation']

        # These three invariance losses all consume post-MMG embeddings.
        barlow_edge_valid1, barlow_edge_valid2 = edge_valid1, edge_valid2
        edge_curriculum_stats = {}
        if self.dino_edge_curriculum_enabled:
            selected, edge_curriculum_stats = select_curriculum_edges(
                edges, object_valid1, object_valid2, edge_valid1, edge_valid2,
                self.dino_edge_hard_fraction, self.dino_edge_min_visible_endpoints)
            # Replace the static endpoint gate for DINO only. Both CE
            # branches and their center updates consume the same subset.
            barlow_edge_valid1 = barlow_edge_valid2 = selected
        elif self.cross_view_alignment == 'dino' and self.dino_edge_min_visible_endpoints > 0:
            # A fixed endpoint floor admits every eligible hard pair from the
            # first step, independently of any curriculum or epoch counter.
            selected, edge_curriculum_stats = select_visible_edges(
                edges, object_valid1, object_valid2, edge_valid1, edge_valid2,
                self.dino_edge_min_visible_endpoints)
            barlow_edge_valid1 = barlow_edge_valid2 = selected
        elif (self.cross_view_alignment in ('barlow_twins', 'dino')
                and self.barlow_require_visible_endpoints):
            # A visible edge can still be missing a private endpoint shape.
            # Reserve such contextual reconstruction for JEPA; Barlow pairs
            # retain both endpoints' evidence in BOTH student views.
            barlow_edge_valid1 = triplet_valid1
            barlow_edge_valid2 = triplet_valid2
        raw_dino_enabled = float(weights.get('edge_raw_dino', self.edge_raw_dino_weight)) > 0
        auxiliary_edge = ((self.edge_invariant_input(edge1['edge_post_dino']),
                           self.edge_invariant_input(edge2['edge_post_dino']))
                          if raw_dino_enabled else None)
        edge_loss, edge_z1, edge_z2, center_edge, edge_barlow = self._cross_view_pair(
            self.edge_invariant_input(student_rel1),
            self.edge_invariant_input(student_rel2),
            self.edge_invariant_input(edge1t_target),
            self.edge_invariant_input(edge2t_target),
            self.student_edge_invariant, self.teacher_edge_invariant,
            self.edge_proto, self.teacher_edge_proto, self.edge_center,
            barlow_edge_valid1, barlow_edge_valid2,
            barlow_projector=self.student_barlow_edge,
            enabled=float(weights.get('edge', 1.)) != 0. or raw_dino_enabled,
            auxiliary_students=auxiliary_edge)
        edge_raw_dino_loss = edge_barlow.get('auxiliary_loss', edge_loss.new_zeros(()))
        obj_raw_dino_enabled = float(weights.get('object_raw_dino', self.object_raw_dino_weight)) > 0
        auxiliary_object = ((edge1['object_post_jepa'], edge2['object_post_jepa'])
                            if obj_raw_dino_enabled else None)
        object_loss, object_z1, object_z2, center_object, object_barlow = self._cross_view_pair(
            student_obj1, student_obj2, object1t_target, object2t_target,
            self.student_object_post, self.teacher_object_post,
            self.object_proto, self.teacher_object_proto,
            self.object_center, object_valid1, object_valid2,
            barlow_projector=self.student_barlow_object,
            enabled=float(weights.get('object', 1.)) != 0. or obj_raw_dino_enabled,
            auxiliary_students=auxiliary_object)
        object_raw_dino_loss = object_barlow.get('auxiliary_loss', object_loss.new_zeros(()))
        object_semantic_group, center_object_semantic, \
            object_semantic_logits1, object_semantic_logits2, \
            object_semantic_stats = self._object_semantic_group_loss(
                object1, object2, edge1t["object_pre"],
                edge2t["object_pre"])
        triplet_enabled = (
            float(weights.get("triplet", 1.0)) != 0.0
            or float(weights.get(
                "triplet_contrast", self.triplet_contrast_weight)) != 0.0)
        if triplet_enabled:
            triplet1 = torch.cat((object1[src], edge1["relation"], object1[dst]), -1)
            triplet2 = torch.cat((object2[src], edge2["relation"], object2[dst]), -1)
            triplet1t = torch.cat((object1t[src], edge1t["relation"], object1t[dst]), -1)
            triplet2t = torch.cat((object2t[src], edge2t["relation"], object2t[dst]), -1)
            triplet_loss, triplet_z1, triplet_z2, center_triplet, triplet_barlow = self._cross_view_pair(
                triplet1, triplet2, triplet1t, triplet2t,
                self.student_triplet, self.teacher_triplet,
                self.triplet_proto, self.teacher_triplet_proto,
                self.triplet_center, triplet_valid1, triplet_valid2,
                enabled=float(weights.get('triplet', 0.0)) != 0.0)
        else:
            triplet_loss = object1.new_zeros(())
            triplet_z1 = triplet_z2 = None
            center_triplet = self.triplet_center.new_empty((0, self.triplet_center.shape[-1]))
            triplet_barlow = {'on_diag': triplet_loss, 'off_diag': triplet_loss,
                              'samples': triplet_loss, 'teacher_entropy': triplet_loss}

        # JEPA-style same-view latent prediction: the student encodes a local
        # point crop and local ego-topology, while the EMA teacher encodes the
        # complete object and graph. Targets are latent embeddings only.
        with torch.no_grad():
            if self.amsa_rho is not None:
                object_target1, object_target2 = object1t_target, object2t_target
                edge_target1, edge_target2 = edge1t_target, edge2t_target
            elif self.topology_masking_mode == 'complementary_tokens':
                # Predict the actual EMA GNN space without a separate learned
                # target MLP that could absorb the alignment objective.
                object_target1, object_target2 = F.normalize(object1t.float(), dim=-1), F.normalize(object2t.float(), dim=-1)
                edge_target1 = F.normalize(edge1t['relation'].float(), dim=-1)
                edge_target2 = F.normalize(edge2t['relation'].float(), dim=-1)
            else:
                object_target1 = self.teacher_object_post(object1t)
                object_target2 = self.teacher_object_post(object2t)
                edge_target1 = self.teacher_edge_invariant(
                    self.edge_invariant_input(edge1t["relation"]))
                edge_target2 = self.teacher_edge_invariant(
                    self.edge_invariant_input(edge2t["relation"]))
        if self.topology_masking_mode == 'complementary_tokens':
            object_prediction1 = self.student_object_predictor(
                edge1['object_post_jepa'] if self.object_jepa_post_only else student_obj1)
            object_prediction2 = self.student_object_predictor(
                edge2['object_post_jepa'] if self.object_jepa_post_only else student_obj2)
            edge_prediction1 = self.student_edge_predictor(student_rel1)
            edge_prediction2 = self.student_edge_predictor(student_rel2)
            object_prediction_valid1, object_prediction_valid2 = object_mask1, object_mask2
            edge_prediction_valid1, edge_prediction_valid2 = edge_mask1, edge_mask2
        else:
            object_prediction1 = self.student_object_predictor(object_z1)
            object_prediction2 = self.student_object_predictor(object_z2)
            object_prediction_valid1, object_prediction_valid2 = object_valid1, object_valid2
        if self.masked_edge_latent_prediction:
            geometry1 = self._masked_edge_geometry(
                edge1["pre_relation"]["geometry"])
            geometry2 = self._masked_edge_geometry(
                edge2["pre_relation"]["geometry"])
            edge_prediction1 = self.student_masked_edge_predictor(torch.cat(
                (object1[src], object1[dst], geometry1), dim=-1))
            edge_prediction2 = self.student_masked_edge_predictor(torch.cat(
                (object2[src], object2[dst], geometry2), dim=-1))
            edge_prediction_valid1 = edge_mask1
            edge_prediction_valid2 = edge_mask2
        elif self.topology_masking_mode != 'complementary_tokens':
            edge_prediction1 = self.student_edge_predictor(edge_z1)
            edge_prediction2 = self.student_edge_predictor(edge_z2)
            edge_prediction_valid1 = edge_valid1
            edge_prediction_valid2 = edge_valid2
        if self.topology_masking_mode == 'complementary_tokens':
            combined_prediction = torch.cat((object_prediction1, object_prediction2))
            combined_target = torch.cat((object_target1, object_target2))
            combined_mask = torch.cat((object_mask1, object_mask2))
            if self.amsa_rho is not None:
                object_latent_masked = amsa.latent_mse(
                    combined_prediction, combined_target, combined_mask)
                object_latent_visible = amsa.latent_mse(
                    combined_prediction, combined_target, ~combined_mask)
                object_latent_unweighted = amsa.latent_mse(combined_prediction, combined_target)
                if self.object_jepa_scope == 'all':
                    sample_weights = torch.where(
                        combined_mask, self.object_jepa_masked_weight, self.object_jepa_visible_weight)
                    object_latent_prediction = amsa.latent_mse(
                        combined_prediction, combined_target, sample_weights=sample_weights)
                else:
                    object_latent_prediction = object_latent_masked
                edge_latent_prediction = amsa.latent_mse(
                    torch.cat((edge_prediction1, edge_prediction2)),
                    torch.cat((edge_target1, edge_target2)),
                    torch.cat((edge_prediction_valid1, edge_prediction_valid2)))
            else:
                object_latent_masked = masked_cosine_alignment(
                    combined_prediction, combined_target, combined_mask)
                object_latent_visible = masked_cosine_alignment(
                    combined_prediction, combined_target, ~combined_mask)
                object_latent_unweighted = cosine_alignment(combined_prediction, combined_target)
                if self.object_jepa_scope == 'all':
                    sample_weights = torch.where(
                        combined_mask,
                        combined_prediction.new_tensor(self.object_jepa_masked_weight),
                        combined_prediction.new_tensor(self.object_jepa_visible_weight))
                    object_latent_prediction = weighted_cosine_alignment(
                        combined_prediction, combined_target, sample_weights)
                else:
                    # Preserve the original masked-query-only objective exactly.
                    object_latent_prediction = object_latent_masked
                edge_latent_prediction = masked_cosine_alignment(
                    torch.cat((edge_prediction1, edge_prediction2)),
                    torch.cat((edge_target1, edge_target2)),
                    torch.cat((edge_prediction_valid1, edge_prediction_valid2)))
        else:
            object_latent_prediction = 0.5 * (
                masked_cosine_alignment(
                    object_prediction1, object_target1, object_valid1)
                + masked_cosine_alignment(
                    object_prediction2, object_target2, object_valid2))
            edge_latent_prediction = 0.5 * (
                masked_cosine_alignment(
                    edge_prediction1, edge_target1, edge_prediction_valid1)
                + masked_cosine_alignment(
                    edge_prediction2, edge_target2, edge_prediction_valid2))

        object_pre_latent_prediction = object1.sum() * 0.0
        if self.student_object_pre_predictor is not None:
            pre_prediction1 = self.student_object_pre_predictor(object1)
            pre_prediction2 = self.student_object_pre_predictor(object2)
            pre_valid = (torch.cat((object_mask1, object_mask2))
                         if self.object_pre_latent_scope == 'masked' else None)
            object_pre_latent_prediction = masked_cosine_alignment(
                torch.cat((pre_prediction1, pre_prediction2)),
                torch.cat((edge1t['object_pre'], edge2t['object_pre'])), pre_valid)

        edge_pre_latent_prediction = edge1['relation'].sum() * 0.0
        if self.student_edge_pre_predictor is not None:
            edge_pre_prediction1 = self.student_edge_pre_predictor(edge1['relation'])
            edge_pre_prediction2 = self.student_edge_pre_predictor(edge2['relation'])
            edge_pre_latent_prediction = masked_cosine_alignment(
                torch.cat((edge_pre_prediction1, edge_pre_prediction2)),
                torch.cat((edge1t['edge_pre'], edge2t['edge_pre'])),
                torch.cat((edge_prediction_valid1, edge_prediction_valid2)))

        prediction_diagnostics = {}
        if self.jepa_diagnostics:
            for name, predictions, targets, masks, groups in (
                    ('object', (object_prediction1, object_prediction2),
                     (object_target1, object_target2),
                     (object_prediction_valid1, object_prediction_valid2), batch_ids[:, 0]),
                    ('relation', (edge_prediction1, edge_prediction2),
                     (edge_target1, edge_target2),
                     (edge_prediction_valid1, edge_prediction_valid2), batch_ids[src, 0])):
                for view, (prediction, target, valid) in enumerate(zip(predictions, targets, masks)):
                    for key, value in jepa_prediction_diagnostics(
                            prediction, target, valid, groups).items():
                        prediction_diagnostics[f'jepa_{name}_view{view}_{key}'] = value
            if self.topology_masking_mode == 'complementary_tokens' and self.object_jepa_scope == 'all':
                # Existing object_view diagnostics remain masked-only, so
                # contextual prediction can still be compared with the baseline.
                for view, (prediction, target, mask) in enumerate(zip(
                        (object_prediction1, object_prediction2),
                        (object_target1, object_target2), (object_mask1, object_mask2))):
                    for cohort, valid in (('all', None), ('visible', ~mask)):
                        for key, value in jepa_prediction_diagnostics(
                                prediction, target, valid, batch_ids[:, 0]).items():
                            prediction_diagnostics[f'jepa_object_{cohort}_view{view}_{key}'] = value
            if self.student_object_pre_predictor is not None:
                for view, (prediction, target, mask) in enumerate(zip(
                        (pre_prediction1, pre_prediction2),
                        (edge1t['object_pre'], edge2t['object_pre']),
                        (object_mask1, object_mask2))):
                    for key, value in jepa_prediction_diagnostics(
                            prediction, target,
                            valid=mask if self.object_pre_latent_scope == 'masked' else None,
                            groups=batch_ids[:, 0]).items():
                        prediction_diagnostics[f'jepa_object_pre_view{view}_{key}'] = value

        zero = object1.new_zeros(())
        object_contrast_w = float(weights.get("object_contrast", self.object_contrast_weight))
        edge_contrast_w = float(weights.get("edge_contrast", self.edge_contrast_weight))
        triplet_contrast_w = float(weights.get("triplet_contrast", self.triplet_contrast_weight))
        object_contrast = edge_contrast = triplet_contrast = zero
        if object_contrast_w != 0.0 or edge_contrast_w != 0.0 or triplet_contrast_w != 0.0:
            object_contrast_valid = None
            edge_contrast_valid = None
            triplet_contrast_valid = None
            if object_mask1 is not None:
                object_contrast_valid = ~(object_mask1 | object_mask2)
            if edge_mask1 is not None:
                edge_contrast_valid = ~(edge_mask1 | edge_mask2)
            if object_contrast_valid is not None and edge_contrast_valid is not None:
                triplet_contrast_valid = (
                    edge_contrast_valid
                    & object_contrast_valid[src]
                    & object_contrast_valid[dst])
            elif edge_contrast_valid is not None:
                triplet_contrast_valid = edge_contrast_valid
            if object_contrast_w != 0.0:
                object_contrast = symmetric_info_nce(
                    object_z1, object_z2, self.contrast_temperature,
                    object_contrast_valid)
            if edge_contrast_w != 0.0:
                edge_contrast = symmetric_info_nce(
                    edge_z1, edge_z2, self.contrast_temperature,
                    edge_contrast_valid)
            if triplet_contrast_w != 0.0:
                triplet_contrast = symmetric_info_nce(
                    triplet_z1, triplet_z2, self.contrast_temperature,
                    triplet_contrast_valid)

        # Direct pre-MMG object loss addresses the weak object encoder found
        # by the online probe. Teacher views are clean/mild targets.
        object_pre_w = float(weights.get("object_pre", self.object_pre_weight))
        object_local_w = float(weights.get("object_local", self.object_local_weight))
        need_vcr_pre = (
            self.topology_masking_mode != 'complementary_tokens'
            and any(float(weights.get(key, default)) != 0 for key, default in (
                ('variance', self.variance_weight), ('covariance', self.covariance_weight),
                ('raw_variance', self.raw_variance_weight))))
        pre_s1 = pre_s2 = pre_t1 = pre_t2 = None
        if object_pre_w != 0.0 or object_local_w != 0.0 or need_vcr_pre:
            pre_s1 = self.student_object_pre(edge1["object_pre"])
            pre_s2 = self.student_object_pre(edge2["object_pre"])
            with torch.no_grad():
                if self.topology_masking_mode == 'complementary_tokens' and object_local_w == 0.0:
                    # Predict raw EMA object_pre directly (asymmetric JEPA predictor)
                    # so an unregularized teacher MLP cannot collapse to a constant.
                    pre_t1 = F.normalize(edge1t["object_pre"].float(), dim=-1)
                    pre_t2 = F.normalize(edge2t["object_pre"].float(), dim=-1)
                else:
                    pre_t1 = self.teacher_object_pre(edge1t["object_pre"])
                    pre_t2 = self.teacher_object_pre(edge2t["object_pre"])
        object_pre_loss = (
            0.5 * (masked_cosine_alignment(pre_s1, pre_t2, object_valid1)
                   + masked_cosine_alignment(pre_s2, pre_t1, object_valid2))
            if object_pre_w != 0.0 else zero)
        if self.object_neighbor_weight > 0:
            with torch.no_grad():
                neighbor_keys = F.normalize(
                    edge1t["object_pre"] + edge2t["object_pre"], dim=-1)
            object_neighbor_loss, neighbor_stats = (
                self._object_relational_neighbor_loss(
                    object1, object2, edge1t["object_pre"],
                    edge2t["object_pre"], object_scene_keys,
                    enabled=object_neighbor_enabled))
            self._update_object_neighbor_bank(
                neighbor_keys, object_scene_keys, object_uids)
        else:
            object_neighbor_loss = zero
            neighbor_stats = {
                'eligible_fraction': zero, 'top1_agreement': zero,
                'teacher_entropy': zero, 'teacher_view_jsd': zero,
                'top1_similarity': zero, 'bank_fill': zero, 'fresh_bank_fill': zero,
            }
        # Preserve object-local evidence across MMG while the two student
        # views see independently corrupted edge context.  Unlike masked-node
        # reconstruction, the easiest solution is now the desired one: carry
        # the object's own Point-MAE information through the residual MMG.
        if object_local_w != 0.0:
            local_s1 = self.student_object_local(object1)
            local_s2 = self.student_object_local(object2)
            object_local_loss = 0.5 * (
                cosine_alignment(local_s1, pre_t2)
                + cosine_alignment(local_s2, pre_t1))
        else:
            object_local_loss = zero

        # Directly preserve the raw transferable node representation.  The
        # clean EMA pre-MMG target is detached by construction; no learned
        # target-side projector can absorb this constraint.
        if float(weights.get("object_raw_transport", self.object_raw_transport_weight)) != 0.0:
            object_raw_transport = 0.5 * (
                masked_cosine_alignment(
                    object1, edge1t["object_pre"], object_valid1)
                + masked_cosine_alignment(
                    object2, edge2t["object_pre"], object_valid2))
        else:
            object_raw_transport = zero

        direction_w = float(weights.get("direction", self.direction_weight))
        factorization_w = float(weights.get("factorization", self.factorization_weight))
        edge_eq_w = float(weights.get("edge_feature_equivariance", self.edge_feature_equivariance_weight))
        need_direction = (direction_w != 0.0 or factorization_w != 0.0 or edge_eq_w != 0.0)
        if not need_direction:
            coupled_axes = False
            direction_loss = direction_vector = direction_class = zero
            direction_vector_unweighted = direction_class_unweighted = zero
            direction_axis = direction_axis_unweighted = direction_equivariance = zero
            direction_axis_unweighted_parts = object1.new_zeros(2)
            edge_feature_equivariance = edge_feature_equivariance_deg = zero
            factorization_loss = zero
            direction_angle_deg = direction_accuracy = zero
            direction_axis_coverage = direction_multilabel_fraction = zero
            direction_equivariance_deg = zero
            class_valid1 = torch.zeros(src.shape[0], dtype=torch.bool, device=src.device)
            class_valid2 = valid1 = valid2 = class_valid1
            class_count = valid_count = zero
        else:
          if self.direction_target_mode == 'partial_order':
            coupled_axes = False
            multilabel_direction = True
            coordinates = [self.student_direction.coordinates(x['relation'])
                           for x in (edge1, edge2)]
            q1, q2 = [F.normalize(x, dim=-1) for x in coordinates]
            direction_logits1, direction_logits2 = [
                x @ self.student_direction_cls.cardinal.T for x in coordinates]
            direction_targets = []
            for points, desc, offsets, edge_mask, node_mask in (
                    (teacher_view1, teacher_descriptor1, teacher_point_offsets1, edge_mask1, object_mask1),
                    (teacher_view2, teacher_descriptor2, teacher_point_offsets2, edge_mask2, object_mask2)):
                target = partial_order_targets(
                    points, desc, edges, point_offsets=offsets,
                    source_relative_to_target=self.direction_source_relative_to_target,
                    semantic_axis_signs=self.direction_axis_signs,
                    margin_m=self.direction_bbox_margin_m,
                    noise_multiplier=self.direction_order_noise_multiplier)
                visible = partial_order_visible(edges, edge_mask, node_mask)
                target['axis_valid'] = target['axis_valid'] & visible[:, None]
                target['axis_weight'] = target['axis_weight'] * visible[:, None]
                target['weights'] = target['weights'] * visible[:, None]
                direction_targets.append(target)
            combined_targets = {key: torch.cat([x[key] for x in direction_targets])
                                for key in ('axis_sign', 'axis_weight', 'axis_valid')}
            combined_scores = torch.cat(coordinates)
            direction_class = partial_order_hinge(
                combined_scores, combined_targets, margin=self.direction_order_margin)
            direction_class_unweighted = partial_order_hinge(
                combined_scores, combined_targets, margin=self.direction_order_margin, weighted=False)
            direction_loss = direction_class
            direction_vector = direction_vector_unweighted = q1.sum()*0.
            direction_axis = direction_axis_unweighted = direction_equivariance = q1.sum()*0.
            direction_axis_unweighted_parts = q1.new_zeros(2)
            target1, target2 = [x['unit'] for x in direction_targets]
            labels1, labels2 = [x['targets'] for x in direction_targets]
            valid1, valid2 = [x['vector_valid'] for x in direction_targets]
            class_valid1, class_valid2 = [x['axis_valid'].any(-1) for x in direction_targets]
          else:
            # Class and continuous supervision share each axis's coordinate.
            coupled_axes = self.direction_classifier_mode in ('raw_axes', 'dual_projector')
            if coupled_axes:
                direction_blocks = [self.student_direction.blocks(x['relation'])
                                    for x in (edge1, edge2)]
                coordinates = [x.mean(-1) for x in direction_blocks]
                q1, q2 = [F.normalize(x, dim=-1) for x in coordinates]
                direction_logits1, direction_logits2 = [
                    x @ self.student_direction_cls.cardinal.T
                    / self.student_direction_cls.temperature
                    for x in coordinates]
            else:
                q1, q2 = [self.student_direction(self.edge_equivariant_input(x['relation']))
                          for x in (edge1, edge2)]
                direction_logits1, direction_logits2 = [
                    self.student_direction_classifier(self.edge_equivariant_input(x['relation']))
                    if self.student_direction_classifier is not None else self.student_direction_cls(q)
                    for x, q in zip((edge1, edge2), (q1, q2))]
            multilabel_direction = self.direction_target_mode == 'bbox_multilabel'
            if multilabel_direction:
                direction_targets = []
                for points, desc, offsets, edge_valid in (
                        (teacher_view1, teacher_descriptor1, teacher_point_offsets1, edge_valid1),
                        (teacher_view2, teacher_descriptor2, teacher_point_offsets2, edge_valid2)):
                    targets = bbox_direction_targets(
                        points, desc, edges, point_offsets=offsets,
                        source_relative_to_target=self.direction_source_relative_to_target,
                        semantic_axis_signs=self.direction_axis_signs,
                        margin_m=self.direction_bbox_margin_m,
                        relative_margin=self.direction_bbox_relative_margin,
                        confidence_scale=self.direction_confidence_scale)
                    if not self.direction_supervise_masked_edges:
                        targets['weights'] = targets['weights'] * edge_valid[:, None]
                        targets['vector_weight'] = targets['vector_weight'] * edge_valid
                        targets['axis_weight'] = targets['axis_weight'] * edge_valid[:, None]
                        targets['vector_valid'] = targets['vector_valid'] & edge_valid
                    direction_targets.append(targets)
                target1, target2 = [x['unit'] for x in direction_targets]
                labels1, labels2 = [x['targets'] for x in direction_targets]
                valid1, valid2 = [x['vector_valid'] for x in direction_targets]
                class_valid1, class_valid2 = [x['weights'].sum(-1) > 0 for x in direction_targets]
            else:
                target1, labels1, valid1, class_valid1 = direction_pseudo_labels(
                    teacher_descriptor1, edges,
                    dominance_margin=self.direction_margin,
                    source_relative_to_target=self.direction_source_relative_to_target,
                    semantic_axis_signs=self.direction_axis_signs)
                target2, labels2, valid2, class_valid2 = direction_pseudo_labels(
                    teacher_descriptor2, edges,
                    dominance_margin=self.direction_margin,
                    source_relative_to_target=self.direction_source_relative_to_target,
                    semantic_axis_signs=self.direction_axis_signs)
            if not self.direction_supervise_masked_edges:
                # Legacy behavior: only visible edges receive geometry supervision.
                valid1 = valid1 & edge_valid1
                valid2 = valid2 & edge_valid2
                class_valid1 = class_valid1 & edge_valid1
                class_valid2 = class_valid2 & edge_valid2
            if multilabel_direction:
                direction_vector = .5 * sum(confidence_vector_loss(q, x['unit'], x['vector_weight'])
                                            for q, x in zip((q1, q2), direction_targets))
                binary_loss = (axis_balanced_binary_loss if coupled_axes
                               else confidence_binary_loss)
                direction_class = .5 * sum(binary_loss(logits, x['targets'], x['weights'])
                                           for logits, x in zip((direction_logits1, direction_logits2), direction_targets))
                direction_vector_unweighted = .5 * sum(confidence_vector_loss(
                    q, x['unit'], (x['vector_weight'] > 0).float())
                    for q, x in zip((q1, q2), direction_targets))
                direction_class_unweighted = .5 * sum(confidence_binary_loss(
                    logits, x['targets'], (x['weights'] > 0).float())
                    for logits, x in zip((direction_logits1, direction_logits2), direction_targets))
            else:
                direction_vector = q1.new_zeros(())
                if valid1.any():
                    direction_vector = direction_vector + (1.0 -
                        (q1[valid1] * target1[valid1]).sum(-1)).mean()
                if valid2.any():
                    direction_vector = direction_vector + (1.0 -
                        (q2[valid2] * target2[valid2]).sum(-1)).mean()
                direction_vector = direction_vector * 0.5
                direction_class = q1.new_zeros(())
                if class_valid1.any():
                    direction_class = direction_class + F.cross_entropy(
                        direction_logits1[class_valid1], labels1[class_valid1])
                if class_valid2.any():
                    direction_class = direction_class + F.cross_entropy(
                        direction_logits2[class_valid2], labels2[class_valid2])
                direction_class = direction_class * 0.5
                direction_vector_unweighted = direction_vector
                direction_class_unweighted = direction_class
            direction_axis = direction_axis_unweighted = q1.new_zeros(())
            direction_axis_unweighted_parts = q1.new_zeros(2)
            if coupled_axes:
                axis_terms, axis_raw_terms, axis_raw_parts = [], [], []
                for blocks, targets in zip(direction_blocks, direction_targets):
                    weighted, _ = raw_axis_coordinate_loss(
                        blocks, targets['unit'], targets['axis_weight'])
                    raw, parts = raw_axis_coordinate_loss(
                        blocks, targets['unit'], (targets['axis_weight'] > 0).float())
                    axis_terms.append(weighted)
                    axis_raw_terms.append(raw)
                    axis_raw_parts.append(parts)
                if self.direction_raw_axis_dim > 0 and 'edge_post_dino' in edge1:
                    raw_dir_blocks = [self.student_direction.blocks(x['edge_post_dino'])
                                      for x in (edge1, edge2)]
                    raw_edge_axis_terms = []
                    for blocks, targets in zip(raw_dir_blocks, direction_targets):
                        weighted, _ = raw_axis_coordinate_loss(
                            blocks, targets['unit'], targets['axis_weight'])
                        raw_edge_axis_terms.append(weighted)
                    direction_axis = 0.5 * (
                        torch.stack(axis_terms).mean()
                        + torch.stack(raw_edge_axis_terms).mean())
                else:
                    direction_axis = torch.stack(axis_terms).mean()
                direction_axis_unweighted = torch.stack(axis_raw_terms).mean()
                direction_axis_unweighted_parts = torch.stack(axis_raw_parts).mean(0)
            equivariant = 1.0 - (q2 * rotate_xy(q1, angle2 - angle1)).sum(-1)
            direction_equivariance = equivariant[(valid1 & valid2)].mean() \
                if (valid1 & valid2).any() else q1.new_zeros(())
            direction_loss = (
                self.direction_vector_weight * direction_vector
                + self.direction_class_weight * direction_class
                + self.direction_axis_weight * direction_axis
                + self.direction_equivariance_weight * direction_equivariance)
          edge_feature_equivariance, edge_feature_equivariance_deg = \
              self._raw_edge_equivariance(
                  edge1["relation"], edge2["relation"], angle2 - angle1,
                  valid1 & valid2) if edge_eq_w != 0.0 else (zero, zero)

          factorization_loss = (0.5 * (
              cross_covariance_regularization(
                  edge_z1[edge_valid1], q1[edge_valid1])
              + cross_covariance_regularization(
                  edge_z2[edge_valid2], q2[edge_valid2]))
              if factorization_w != 0.0 else zero)
          with torch.no_grad():
              valid_count = valid1.sum() + valid2.sum()
              if valid_count:
                  angular_sum = torch.acos(
                      (q1[valid1] * target1[valid1]).sum(-1).clamp(-1, 1)).sum()
                  angular_sum += torch.acos(
                      (q2[valid2] * target2[valid2]).sum(-1).clamp(-1, 1)).sum()
                  direction_angle_deg = angular_sum / valid_count \
                      * (180.0 / math.pi)
              else:
                  direction_angle_deg = q1.new_zeros(())
              direction_axis_coverage = direction_multilabel_fraction = q1.new_zeros(())
              if multilabel_direction:
                  correct = q1.new_zeros(())
                  class_count = q1.new_zeros(())
                  coverages, multi_fractions = [], []
                  for logits, target in zip((direction_logits1, direction_logits2), direction_targets):
                      known = target['weights'].reshape(-1, 2, 2)[..., 0] > 0
                      predicted_axis = logits.reshape(-1, 2, 2).argmax(-1)
                      target_axis = target['targets'].reshape(-1, 2, 2).argmax(-1)
                      correct += ((predicted_axis == target_axis) & known).sum()
                      class_count += known.sum()
                      if known.numel():
                          coverages.append(known.float().mean())
                          multi_fractions.append(known.all(-1).float().mean())
                  direction_accuracy = correct / class_count.clamp_min(1)
                  if coverages:
                      direction_axis_coverage = torch.stack(coverages).mean()
                      direction_multilabel_fraction = torch.stack(multi_fractions).mean()
              else:
                  class_count = class_valid1.sum() + class_valid2.sum()
              if not multilabel_direction and class_count:
                  correct = (direction_logits1[class_valid1].argmax(-1)
                             == labels1[class_valid1]).sum()
                  correct += (direction_logits2[class_valid2].argmax(-1)
                              == labels2[class_valid2]).sum()
                  direction_accuracy = correct.float() / class_count
              elif not multilabel_direction:
                  direction_accuracy = q1.new_zeros(())
              eq_valid = valid1 & valid2
              if eq_valid.any():
                  direction_equivariance_deg = torch.acos(
                      (q2[eq_valid] * rotate_xy(
                          q1, angle2 - angle1)[eq_valid]).sum(-1)
                      .clamp(-1, 1)).mean() * (180.0 / math.pi)
              else:
                  direction_equivariance_deg = q1.new_zeros(())

        prototype_balance_terms = []
        if (self.cross_view_alignment == 'dino'
                and float(weights.get("edge", 1.0)) != 0.0):
            prototype_balance_terms.extend((
                prototype_balance_loss(
                    self.edge_proto(edge_z1[edge_valid1]),
                    self.student_temperature),
                prototype_balance_loss(
                    self.edge_proto(edge_z2[edge_valid2]),
                    self.student_temperature)))
        if (self.cross_view_alignment == 'dino'
                and float(weights.get("object", 1.0)) != 0.0):
            prototype_balance_terms.extend((
                prototype_balance_loss(
                    self.object_proto(object_z1), self.student_temperature),
                prototype_balance_loss(
                    self.object_proto(object_z2), self.student_temperature)))
        if (self.object_semantic_group_weight > 0
                and object_semantic_logits1 is not None):
            prototype_balance_terms.extend((
                prototype_balance_loss(
                    object_semantic_logits1, self.student_temperature),
                prototype_balance_loss(
                    object_semantic_logits2, self.student_temperature)))
        if triplet_enabled and self.cross_view_alignment == 'dino':
            prototype_balance_terms.extend((
                prototype_balance_loss(
                    self.triplet_proto(triplet_z1[triplet_valid1]),
                    self.student_temperature),
                prototype_balance_loss(
                    self.triplet_proto(triplet_z2[triplet_valid2]),
                    self.student_temperature)))
        prototype_balance = (torch.stack(prototype_balance_terms).mean()
                             if prototype_balance_terms else
                             object1.new_zeros(()))
        edge_proto_entropy, edge_proto_active = prototype_usage(
            center_edge, self.teacher_temperature, self.edge_center,
            norm_mode=self.dino_teacher_norm,
            sinkhorn_iters=self.dino_sinkhorn_iters)
        object_proto_entropy, object_proto_active = prototype_usage(
            center_object, self.teacher_temperature, self.object_center,
            norm_mode=self.dino_teacher_norm,
            sinkhorn_iters=self.dino_sinkhorn_iters)
        triplet_proto_entropy, triplet_proto_active = prototype_usage(
            center_triplet, self.teacher_temperature, self.triplet_center,
            norm_mode=self.dino_teacher_norm,
            sinkhorn_iters=self.dino_sinkhorn_iters)

        variance_loss = covariance_loss = raw_variance_loss = zero
        raw_object_variance = raw_edge_variance = zero
        raw_vcr_variance_loss = raw_vcr_covariance_loss = zero
        intra_scene_energy_loss = intra_scene_obj_loss = intra_scene_edge_loss = zero
        raw_mean_anchor_loss = zero
        intra_scene_stats = {
            'intra_scene_energy_obj_post': zero,
            'intra_scene_energy_obj_ref': zero,
            'intra_scene_energy_obj_active': zero,
            'intra_scene_energy_edge_post': zero,
            'intra_scene_energy_edge_ref': zero,
            'intra_scene_energy_edge_active': zero,
        }
        var_w = float(weights.get('variance', self.variance_weight))
        cov_w = float(weights.get('covariance', self.covariance_weight))
        raw_var_w = float(weights.get('raw_variance', self.raw_variance_weight))
        raw_vcr_var_w = float(weights.get('raw_vcr_variance', self.raw_vcr_variance_weight))
        raw_vcr_cov_w = float(weights.get('raw_vcr_covariance', self.raw_vcr_covariance_weight))
        intra_energy_w = float(weights.get('intra_scene_energy', self.intra_scene_energy_weight))
        raw_mean_anchor_w = float(weights.get('raw_mean_anchor', self.raw_mean_anchor_weight))
        if var_w != 0.0 or cov_w != 0.0:
            variance_terms, covariance_terms = [], []
            regularized_embeddings = [
                edge_z1[edge_valid1], edge_z2[edge_valid2],
                object_z1, object_z2, pre_s1, pre_s2]
            if self.topology_masking_mode == 'complementary_tokens':
                # Put anti-collapse pressure on the transferable GNN space used
                # by JEPA, not on otherwise-unused learned projection heads.
                # Intentional low-dimensional XY factors must not be whitened
                # against one another, or the geometry loss and covariance loss
                # would directly fight. Semantic regularization stays unchanged.
                start = 2 * self.direction_raw_axis_dim
                regularized_embeddings = [F.normalize(x, dim=-1) for x in (
                    object1, object2, edge1['relation'][:, start:],
                    edge2['relation'][:, start:])]
            if triplet_enabled:
                regularized_embeddings.extend((
                    triplet_z1[triplet_valid1], triplet_z2[triplet_valid2]))
            for embedding in regularized_embeddings:
                variance, covariance = variance_covariance_regularization(embedding)
                variance_terms.append(variance)
                covariance_terms.append(covariance)
            variance_loss = torch.stack(variance_terms).mean()
            covariance_loss = torch.stack(covariance_terms).mean()
        if (raw_vcr_var_w != 0.0 or raw_vcr_cov_w != 0.0) and 'raw_node' in edge1:
            # Close the ARAP residual-shielding loophole by applying full-rank
            # variance + covariance pressure directly to pre-residual raw GNN outputs.
            start = 2 * self.direction_raw_axis_dim
            raw_vcr_terms, raw_cov_terms = [], []
            for raw_emb in (
                    edge1['raw_node'], edge2['raw_node'],
                    edge1['raw_edge'][:, start:], edge2['raw_edge'][:, start:]):
                rv, rc = variance_covariance_regularization(F.normalize(raw_emb, dim=-1))
                raw_vcr_terms.append(rv)
                raw_cov_terms.append(rc)
            raw_vcr_variance_loss = torch.stack(raw_vcr_terms).mean()
            raw_vcr_covariance_loss = torch.stack(raw_cov_terms).mean()
        if intra_energy_w != 0.0 and 'raw_node' in edge1:
            # Close the Law-of-Total-Covariance blindspot by enforcing a scene-internal
            # complete-graph Dirichlet energy floor on raw GNN nodes and edges.
            start = 2 * self.direction_raw_axis_dim
            node_groups = batch_ids[:, 0]
            edge_groups = batch_ids[src, 0]
            obj_e1, obj_s1 = intra_scene_spectral_energy_floor(
                edge1['raw_node'], edge1t['object_pre'], node_groups,
                rho=self.intra_scene_energy_rho)
            obj_e2, obj_s2 = intra_scene_spectral_energy_floor(
                edge2['raw_node'], edge2t['object_pre'], node_groups,
                rho=self.intra_scene_energy_rho)
            edge_e1, edge_s1 = intra_scene_spectral_energy_floor(
                edge1['raw_edge'][:, start:], edge1t['edge_pre'][:, start:], edge_groups,
                rho=self.intra_scene_energy_rho)
            edge_e2, edge_s2 = intra_scene_spectral_energy_floor(
                edge2['raw_edge'][:, start:], edge2t['edge_pre'][:, start:], edge_groups,
                rho=self.intra_scene_energy_rho)
            intra_scene_obj_loss = 0.5 * (obj_e1 + obj_e2)
            intra_scene_edge_loss = 0.5 * (edge_e1 + edge_e2)
            intra_scene_energy_loss = 0.5 * (intra_scene_obj_loss + intra_scene_edge_loss)
            intra_scene_stats = {
                'intra_scene_energy_obj_post': 0.5 * (obj_s1['post_energy'] + obj_s2['post_energy']),
                'intra_scene_energy_obj_ref': 0.5 * (obj_s1['ref_energy'] + obj_s2['ref_energy']),
                'intra_scene_energy_obj_active': 0.5 * (obj_s1['active_fraction'] + obj_s2['active_fraction']),
                'intra_scene_energy_edge_post': 0.5 * (edge_s1['post_energy'] + edge_s2['post_energy']),
                'intra_scene_energy_edge_ref': 0.5 * (edge_s1['ref_energy'] + edge_s2['ref_energy']),
                'intra_scene_energy_edge_active': 0.5 * (edge_s1['active_fraction'] + edge_s2['active_fraction']),
            }
        if raw_mean_anchor_w != 0.0 and 'raw_node' in edge1:
            # Penalize the unit-sphere global mean offset ||mean(u)||_2^2
            # (~ mean_pairwise_cosine of raw_node) that LayerNorm and scene-centering
            # J_s cannot observe, preventing late-stage cone drift without norm collapse.
            u1 = F.normalize(edge1['raw_node'].float(), dim=-1, eps=1e-6)
            u2 = F.normalize(edge2['raw_node'].float(), dim=-1, eps=1e-6)
            raw_mean_anchor_loss = 0.5 * (
                u1.mean(dim=0).square().sum() + u2.mean(dim=0).square().sum())
        if raw_var_w != 0.0:
            # The transferable representation is the raw MMG output, not its
            # pre-training-only projector. A projector can otherwise absorb the
            # anti-collapse pressure while MMG itself converges to a nearly
            # constant vector. Direct variance pressure closes that shortcut.
            raw_object_variance = 0.5 * (
                variance_regularization(F.normalize(object1, dim=-1))
                + variance_regularization(F.normalize(object2, dim=-1)))
            if self.direction_raw_axis_dim:
                start = 2 * self.direction_raw_axis_dim
                raw_edge_variance = .5 * sum(variance_regularization(
                    F.normalize(x['relation'][valid, start:], dim=-1))
                    for x, valid in ((edge1, edge_valid1), (edge2, edge_valid2)))
            elif self.edge_equivariant_dim > 0:
                raw_edge_blocks = (
                    self.edge_invariant_input(edge1["relation"])[edge_valid1],
                    self.edge_invariant_input(edge2["relation"])[edge_valid2],
                    self.edge_equivariant_input(edge1["relation"])[edge_valid1],
                    self.edge_equivariant_input(edge2["relation"])[edge_valid2])
                raw_edge_variance = torch.stack([
                    variance_regularization(F.normalize(block, dim=-1))
                    for block in raw_edge_blocks]).mean()
            else:
                raw_edge_variance = 0.5 * (
                    variance_regularization(
                        F.normalize(edge1["relation"][edge_valid1], dim=-1))
                    + variance_regularization(
                        F.normalize(edge2["relation"][edge_valid2], dim=-1)))
            raw_variance_loss = 0.5 * (
                raw_object_variance + raw_edge_variance)

        alignment_total = (
            weights.get("edge", 1.0) * edge_loss
            + weights.get('edge_raw_dino', self.edge_raw_dino_weight) * edge_raw_dino_loss
            + weights.get("object", 1.0) * object_loss
            + weights.get('object_raw_dino', self.object_raw_dino_weight) * object_raw_dino_loss
            + weights.get("triplet", 1.0) * triplet_loss
            + weights.get("object_pre", self.object_pre_weight)
            * object_pre_loss
            + weights.get("object_raw_transport",
                          self.object_raw_transport_weight)
            * object_raw_transport
            + weights.get("object_local", self.object_local_weight)
            * object_local_loss
            + weights.get("object_neighbor", self.object_neighbor_weight)
            * object_neighbor_loss
            + weights.get("object_semantic_group",
                          self.object_semantic_group_weight)
            * object_semantic_group
            + weights.get("object_latent", self.object_latent_weight)
            * object_latent_prediction
            + weights.get("object_pre_latent", self.object_pre_latent_weight)
            * object_pre_latent_prediction
            + weights.get("edge_latent", self.edge_latent_weight)
            * edge_latent_prediction
            + weights.get("edge_pre_latent", self.edge_pre_latent_weight)
            * edge_pre_latent_prediction
            + weights.get("object_contrast", self.object_contrast_weight)
            * object_contrast
            + weights.get("edge_contrast", self.edge_contrast_weight)
            * edge_contrast
            + weights.get("triplet_contrast", self.triplet_contrast_weight)
            * triplet_contrast)
        proxy_total = (
            weights.get("direction", self.direction_weight) * direction_loss
            + weights.get("edge_feature_equivariance",
                          self.edge_feature_equivariance_weight)
            * edge_feature_equivariance
            + weights.get("factorization", self.factorization_weight)
            * factorization_loss)
        collapse_regularization = (
            weights.get("prototype_balance",
                        self.prototype_balance_weight) * prototype_balance
            + weights.get("variance", self.variance_weight) * variance_loss
            + weights.get("covariance", self.covariance_weight)
            * covariance_loss
            + weights.get("raw_variance", self.raw_variance_weight)
            * raw_variance_loss
            + raw_vcr_var_w * raw_vcr_variance_loss
            + raw_vcr_cov_w * raw_vcr_covariance_loss
            + intra_energy_w * intra_scene_energy_loss
            + raw_mean_anchor_w * raw_mean_anchor_loss)
        if self.amsa_rho is not None:
            collapse_regularization = collapse_regularization + self.amsa_spectral_weight * spectral_loss
        if self.tssa_full_view_cosine:
            collapse_regularization = collapse_regularization + full_edge_regularization
        if self.tssa_settings is not None and self.tssa_settings.get('pre_edge_vcr_weight', 0.) > 0.:
            variance1, covariance1 = variance_covariance_regularization(
                edge1['edge_pre'], scale_unit_rows=False)
            variance2, covariance2 = variance_covariance_regularization(
                edge2['edge_pre'], scale_unit_rows=False)
            pre_edge_variance = .5 * (variance1 + variance2)
            pre_edge_covariance = .5 * (covariance1 + covariance2)
            pre_edge_vcr = (pre_edge_variance
                            + self.tssa_settings['pre_edge_covariance_ratio'] * pre_edge_covariance)
            collapse_regularization = (
                collapse_regularization + self.tssa_settings['pre_edge_vcr_weight'] * pre_edge_vcr)
            amsa_stats.update(tssa_pre_edge_vcr=pre_edge_vcr.detach(),
                              tssa_pre_edge_variance=pre_edge_variance.detach(),
                              tssa_pre_edge_covariance=pre_edge_covariance.detach())
        total = alignment_total + proxy_total + collapse_regularization
        logs = {
            "loss": total.detach(), "edge_invariant": edge_loss.detach(),
            "edge_raw_dino": edge_raw_dino_loss.detach(),
            "object_raw_dino": object_raw_dino_loss.detach(),
            "alignment_total": alignment_total.detach(),
            "proxy_total": proxy_total.detach(),
            "collapse_regularization": collapse_regularization.detach(),
            "object_post": object_loss.detach(),
            "object_dino_weight_applied": object1.new_tensor(
                float(weights.get("object", 1.0))
                if self.cross_view_alignment == 'dino' else 0.0),
            "object_barlow_weight_applied": object1.new_tensor(
                float(weights.get("object", 1.0))
                if self.cross_view_alignment == 'barlow_twins' else 0.0),
            "edge_barlow_weight_applied": object1.new_tensor(
                float(weights.get("edge", 1.0))
                if self.cross_view_alignment == 'barlow_twins' else 0.0),
            "object_pre": object_pre_loss.detach(),
            "object_raw_transport": object_raw_transport.detach(),
            "object_local_retention": object_local_loss.detach(),
            "object_neighbor": object_neighbor_loss.detach(),
            "object_neighbor_enabled": object1.new_tensor(
                float(bool(object_neighbor_enabled))),
            "object_neighbor_eligible_fraction": neighbor_stats[
                'eligible_fraction'].detach(),
            "object_neighbor_top1_agreement": neighbor_stats[
                'top1_agreement'].detach(),
            "object_neighbor_teacher_entropy": neighbor_stats[
                'teacher_entropy'].detach(),
            "object_neighbor_teacher_view_jsd": neighbor_stats[
                'teacher_view_jsd'].detach(),
            "object_neighbor_top1_similarity": neighbor_stats[
                'top1_similarity'].detach(),
            "object_neighbor_bank_fill": neighbor_stats[
                'bank_fill'].detach(),
            "object_neighbor_fresh_bank_fill": neighbor_stats[
                'fresh_bank_fill'].detach(),
            "object_semantic_group": object_semantic_group.detach(),
            "object_semantic_group_initialized": object_semantic_stats[
                'initialized'].detach(),
            "object_semantic_group_eligible_fraction": object_semantic_stats[
                'eligible_fraction'].detach(),
            "object_semantic_group_teacher_entropy": object_semantic_stats[
                'teacher_entropy'].detach(),
            "object_semantic_group_teacher_margin": object_semantic_stats[
                'teacher_margin'].detach(),
            "object_semantic_group_prototype_entropy": object_semantic_stats[
                'prototype_entropy'].detach(),
            "object_semantic_group_prototype_active": object_semantic_stats[
                'prototype_active'].detach(),
            "object_latent_prediction": object_latent_prediction.detach(),
            "object_pre_latent_prediction": object_pre_latent_prediction.detach(),
            "edge_latent_prediction": edge_latent_prediction.detach(),
            "edge_pre_latent_prediction": edge_pre_latent_prediction.detach(),
            "edge_latent_target_fraction": (
                0.5 * (edge_prediction_valid1.float().mean()
                       + edge_prediction_valid2.float().mean())).detach(),
            "triplet": triplet_loss.detach(),
            "object_contrast": object_contrast.detach(),
            "object_contrast_weight_applied": object1.new_tensor(
                float(weights.get(
                    "object_contrast", self.object_contrast_weight))),
            "edge_contrast": edge_contrast.detach(),
            "triplet_contrast": triplet_contrast.detach(),
            "direction": direction_loss.detach(),
            "direction_vector": direction_vector.detach(),
            "direction_class": direction_class.detach(),
            "direction_vector_unweighted": direction_vector_unweighted.detach(),
            "direction_class_unweighted": direction_class_unweighted.detach(),
            "direction_equivariance": direction_equivariance.detach(),
            "direction_angle_deg": direction_angle_deg.detach(),
            "direction_accuracy": direction_accuracy.detach(),
            "direction_axis_accuracy": direction_accuracy.detach(),
            "direction_axis_coverage": direction_axis_coverage.detach(),
            "direction_multilabel_fraction": direction_multilabel_fraction.detach(),
            "direction_equivariance_deg": direction_equivariance_deg.detach(),
            "edge_feature_equivariance": edge_feature_equivariance.detach(),
            "edge_feature_equivariance_deg":
            edge_feature_equivariance_deg.detach(),
            "direction_class_coverage": class_valid1.float().mean().detach(),
            "direction_class_samples": (class_valid1.sum() + class_valid2.sum()).to(object1.dtype).detach(),
            "direction_vector_samples": (valid1.sum() + valid2.sum()).to(object1.dtype).detach(),
            "edge_factorization": factorization_loss.detach(),
            "prototype_balance": prototype_balance.detach(),
            "edge_prototype_entropy": edge_proto_entropy.detach(),
            "edge_prototype_active": edge_proto_active.detach(),
            "object_prototype_entropy": object_proto_entropy.detach(),
            "object_prototype_active": object_proto_active.detach(),
            "triplet_prototype_entropy": triplet_proto_entropy.detach(),
            "triplet_prototype_active": triplet_proto_active.detach(),
            "object_mask_fraction": (object_mask1.float().mean().detach()
                                     if object_mask1 is not None else
                                     object1.new_zeros(())),
            "edge_mask_fraction": (edge_mask1.float().mean().detach()
                                   if edge_mask1 is not None else
                                   object1.new_zeros(())),
            "variance": variance_loss.detach(),
            "covariance": covariance_loss.detach(),
            "raw_variance": raw_variance_loss.detach(),
            "raw_object_variance": raw_object_variance.detach(),
            "raw_edge_variance": raw_edge_variance.detach(),
            "raw_vcr_variance": raw_vcr_variance_loss.detach(),
            "raw_vcr_covariance": raw_vcr_covariance_loss.detach(),
            "intra_scene_energy": intra_scene_energy_loss.detach(),
            "intra_scene_energy_obj_loss": intra_scene_obj_loss.detach(),
            "intra_scene_energy_edge_loss": intra_scene_edge_loss.detach(),
            "raw_mean_anchor": raw_mean_anchor_loss.detach(),
            **intra_scene_stats,
            "_center_edge": center_edge,
            "_center_object": center_object,
            "_center_triplet": center_triplet,
            "_center_object_semantic": center_object_semantic,
        }
        if self.direction_target_mode == 'partial_order':
            logs['_direction_objective'] = weights.get('direction', self.direction_weight) * direction_loss
            logs['_jepa_objective'] = alignment_total
            logs['direction_order_hinge'] = direction_class_unweighted.detach()
            logs['direction_weight_applied'] = object1.new_tensor(float(weights.get('direction', self.direction_weight)))
        if self.cross_view_alignment == 'dino':
            logs.update(
                dino_object_visible_pairs=object_barlow['samples'].detach(),
                dino_edge_visible_pairs=edge_barlow['samples'].detach(),
                dino_object_teacher_entropy=object_barlow['teacher_entropy'].detach(),
                dino_edge_teacher_entropy=edge_barlow['teacher_entropy'].detach(),
                dino_object_center_norm=self.object_center.detach().norm(),
                dino_edge_center_norm=self.edge_center.detach().norm())
            if self.edge_raw_dino_weight > 0:
                logs.update(dino_edge_raw_weight_applied=object1.new_tensor(
                    float(weights.get('edge_raw_dino', self.edge_raw_dino_weight))),
                    dino_edge_raw_visible_pairs=edge_barlow['samples'].detach())
            if self.object_raw_dino_weight > 0:
                logs.update(dino_object_raw_weight_applied=object1.new_tensor(
                    float(weights.get('object_raw_dino', self.object_raw_dino_weight))),
                    dino_object_raw_visible_pairs=object_barlow['samples'].detach())
            logs.update(edge_curriculum_stats)
        logs.update(prediction_diagnostics)
        if coupled_axes:
            logs.update(
                direction_axis=direction_axis.detach(),
                direction_axis_unweighted=direction_axis_unweighted.detach(),
                direction_axis_x_unweighted=direction_axis_unweighted_parts[0].detach(),
                direction_axis_y_unweighted=direction_axis_unweighted_parts[1].detach())
        if self.topology_masking_mode == 'complementary_tokens':
            logs.update(
                object_latent_prediction_unweighted=object_latent_unweighted.detach(),
                object_latent_masked=object_latent_masked.detach(),
                object_latent_visible=object_latent_visible.detach(),
                object_jepa_masked_weight=object1.new_tensor(self.object_jepa_masked_weight),
                object_jepa_visible_weight=object1.new_tensor(self.object_jepa_visible_weight),
                object_jepa_all_nodes=object1.new_tensor(float(self.object_jepa_scope == 'all')))
            if self.jepa_diagnostics:
                for name, result, visible in (
                        ('student0', edge1, triplet_valid1),
                        ('student1', edge2, triplet_valid2),
                        ('teacher', edge1t, None)):
                    for key, value in relation_health(
                            result['pre_relation'], result['edge_pre'], visible).items():
                        logs[f'relation_health_{name}_{key}'] = value
            for name, masks in (('object', (object_mask1, object_mask2)),
                                ('edge', (edge_mask1, edge_mask2))):
                for view, mask in enumerate(masks):
                    logs[f'topology_{name}_view{view}_mask_fraction'] = (
                        mask.float().mean().detach() if mask.numel() else total.detach() * 0)
            if self.reliable_context_masking:
                for view, (nm, em) in enumerate(((object_mask1, edge_mask1), (object_mask2, edge_mask2))):
                    node_count, edge_count = context_support(edges, nm, em, self._context_receiver_row())
                    for name, counts, query, required in (
                            ('object', node_count, nm, self.min_visible_context_neighbors),
                            ('edge', edge_count, em, 2)):
                        prefix = f'topology_context_{name}_view{view}'
                        logs[prefix + '_queries'] = query.sum().detach().to(total.dtype)
                        logs[prefix + '_minimum'] = (counts[query].min().detach().to(total.dtype)
                            if query.any() else total.detach().new_zeros(()))
                        logs[prefix + '_violations'] = (query & (counts < required)).sum().detach().to(total.dtype)
        for stream, diagnostics in (('object', object_barlow),
                                    ('edge', edge_barlow),
                                    ('triplet', triplet_barlow)):
            for name, value in diagnostics.items():
                logs[f'barlow_{stream}_{name}'] = value
        if (self.student_mmg is not None and
                getattr(self.student_mmg, 'residual_enabled', False)):
            logs["mmg_node_residual_scale"] = \
                self.student_mmg.node_context_scale().detach()
            logs["mmg_edge_residual_scale"] = \
                self.student_mmg.edge_context_scale().detach()
        for role, res1, res2 in (('student', edge1, edge2), ('teacher', edge1t, edge2t)):
            rs1 = res1.get('riemannian_stats')
            rs2 = res2.get('riemannian_stats')
            if rs1 and rs2:
                for key in rs1:
                    logs[f'riemannian_{role}_{key}'] = 0.5 * (rs1[key].detach() + rs2[key].detach())
        logs.update(amsa_stats)
        return total, logs
