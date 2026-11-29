#!/usr/bin/env python3
"""Start CTARM-iBOT relation/vertex pre-training without multimodal supervision."""
import argparse, hashlib, json, math, os, random, sys, tempfile
from contextlib import redirect_stdout
import numpy as np
import torch
from torch.utils.data import DataLoader
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.preprocessing import normalize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.dataset.DataLoader import collate_fn_mmg
from src.dataset.scannetpp_pretrain import mixed_pretrain_dataset
from src.model.model_pretained_self import MMGNet
from src.pretrain import amsa, tssa
from src.pretrain.ctarm_ibot import CTARMiBOT
from src.model.model_utils.point_sampling import resample_point_indices, resample_points
from src.utils.config import Config
from src.pretrain.shared_topology import shared_topology_indices
from src.pretrain.precision import training_autocast, validate_precision
from src.pretrain.auxiliary_budget import (
    AuxiliaryGradientBudget, partial_order_schedule)
from src.pretrain.training_schedule import (learning_rate_scale,
    scheduled_direction_weight, scheduled_barlow_weights,
    scheduled_dino_edge_hard_fraction, scheduled_teacher_mmg_residual_weight,
    scheduled_spectral_anchor_angles)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


def current_mmg_context_alpha(mmg):
    if mmg is None or not getattr(mmg, 'residual_enabled', False):
        return None
    return float(mmg.node_context_scale().detach().cpu())


def mmg_residual_snapshot(mmg, prefix):
    if mmg is None or not getattr(mmg, 'residual_enabled', False):
        return {prefix + '_object_alpha': None, prefix + '_edge_alpha': None}
    values = {
        prefix + '_object_alpha': float(mmg.node_context_scale().detach().cpu()),
        prefix + '_edge_alpha': float(mmg.edge_context_scale().detach().cpu()),
    }
    if getattr(mmg, 'residual_mode', None) in ('learnable', 'riemannian_orthogonal', 'spectral_anchor'):
        values[prefix + '_object_alpha_parameter'] = float(mmg.node_residual_scale.detach().cpu())
        values[prefix + '_edge_alpha_parameter'] = float(mmg.edge_residual_scale.detach().cpu())
    return values


def append_jsonl(path, record):
    with open(path, 'a') as handle:
        handle.write(json.dumps(record, sort_keys=True) + '\n')



def capture_rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.random.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def validate_barlow_resume_transition(saved_config, config, start_epoch):
    """Permit only adding Object/Edge Barlow after a JEPA checkpoint."""
    previous = dict(saved_config['objectives'])
    current = dict(config['objectives'])
    old_weights = dict(previous.pop('loss_weights'))
    new_weights = dict(current.pop('loss_weights'))
    if previous != current or current.get('cross_view_alignment') != 'barlow_twins':
        raise ValueError('Barlow resume may change only Object/Edge loss weights')
    for name in ('object', 'edge'):
        old = float(old_weights.pop(name))
        new = float(new_weights.pop(name))
        if old != 0. or not math.isfinite(new) or new <= 0.:
            raise ValueError('Barlow resume requires zero-to-positive Object/Edge weights')
    if old_weights != new_weights:
        raise ValueError('Barlow resume cannot change JEPA or regularizer weights')
    if config['training'].get('barlow_schedule') != {
            'start_epoch': start_epoch + 1, 'ramp_epochs': 1}:
        raise ValueError('Barlow must start immediately at the next resumed epoch')


def validate_dino_resume_transition(saved_config, config, start_epoch):
    previous, current = dict(saved_config['objectives']), dict(config['objectives'])
    old_weights, new_weights = dict(previous.pop('loss_weights')), dict(current.pop('loss_weights'))
    if previous.pop('cross_view_alignment') != 'barlow_twins' or current.pop('cross_view_alignment') != 'dino':
        raise ValueError('DINO transition must replace the previous Barlow alignment family')
    if not current.pop('dino_visible_pairs_only', False):
        raise ValueError('DINO transition requires joint visible pairs only')
    previous.pop('dino_visible_pairs_only', None)
    if previous != current:
        raise ValueError('DINO transition cannot change JEPA or other objective settings')
    for name in ('object', 'edge'):
        if float(old_weights.pop(name)) != 0. or float(new_weights.pop(name)) != .1:
            raise ValueError('DINO transition requires original zero weights and new weights0.1')
    if old_weights != new_weights:
        raise ValueError('DINO transition cannot alter JEPA or regularizers')
    if config['training'].get('barlow_schedule') is not None:
        raise ValueError('DINO transition must disable the Barlow schedule')
    if config['training'].get('dino_schedule') != {'start_epoch': start_epoch + 1, 'ramp_epochs': 5}:
        raise ValueError('DINO transition must start next epoch with5-epoch ramp')


def resume_training(checkpoint, pretrainer, optimizer, config, total_epochs, seed,
                    allow_object_pre_scope_change=False, allow_barlow_resume=False,
                    allow_dino_resume=False):
    """Restore both networks and AdamW; reject incompatible experiment changes."""
    saved_config = checkpoint['pretrain_config']
    if allow_dino_resume:
        validate_dino_resume_transition(saved_config, config, int(checkpoint['epoch']))
    if allow_barlow_resume:
        validate_barlow_resume_transition(saved_config, config, int(checkpoint['epoch']))
    for section in ('base_config', 'model_overrides', 'dataset_overrides', 'mixed_dataset',
                    'augmentation', 'objectives'):
        if saved_config.get(section) != config.get(section):
            if section == 'objectives' and allow_dino_resume:
                continue  # Exact permitted transition already validated.
            if section == 'objectives' and allow_barlow_resume:
                continue  # The narrowly scoped validator above checked this transition.
            if section == 'objectives' and allow_object_pre_scope_change:
                previous = dict(saved_config.get(section, {}))
                current = dict(config.get(section, {}))
                old_scope = previous.pop('object_pre_latent_scope', 'all')
                new_scope = current.pop('object_pre_latent_scope', 'all')
                if old_scope == 'all' and new_scope == 'masked' and previous == current:
                    continue
            raise ValueError('Resume configuration differs in ' + section)
    for name in ('seed', 'lr', 'batch_size', 'accum_steps', 'weight_decay',
                 'scheduler_total_epochs', 'object_encoder_lr_scale',
                 'encoder_lr_scale', 'mmg_lr_scale', 'max_edges',
                 'probe_encoder_role', 'probe_disable_mmg_residual',
                 'probe_all_feature_spaces', 'probe_post_only',
                 'selection_metrics', 'partial_order_schedule',
                 'direction_gradient_ratio', 'lr_warmup_epochs', 'direction_schedule',
                 'teacher_mmg_residual_schedule', 'student_mmg_residual', 'barlow_schedule',
                 'object_gradient_checkpointing', 'dino_schedule', 'dino_edge_curriculum'):
        if saved_config.get('training', {}).get(name) != config.get('training', {}).get(name):
            if name in ('barlow_schedule', 'dino_schedule') and allow_dino_resume:
                continue
            if name == 'barlow_schedule' and allow_barlow_resume:
                continue  # Only the validated immediate onset is allowed.
            raise ValueError('Resume configuration differs in training.' + name)
    start_epoch, iteration = int(checkpoint['epoch']), int(checkpoint['iteration'])
    if not 0 <= start_epoch < total_epochs:
        raise ValueError('Resume epoch must precede the requested total epochs')
    pretrainer.load_state_dict(checkpoint['pretrainer'], strict=True)
    optimizer.load_state_dict(checkpoint['optimizer'])
    pretrainer._freeze_teacher()
    rng = checkpoint.get('rng_state')
    if rng is None:
        # Legacy checkpoints did not persist RNG streams. Continue with a
        # deterministic fresh stream, without resetting model/optimizer state.
        seed_all(seed + start_epoch)
    else:
        random.setstate(rng['python']); np.random.set_state(rng['numpy'])
        torch.random.set_rng_state(rng['torch'].cpu())
        if rng['cuda'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in rng['cuda']])
    return start_epoch, iteration, rng is not None


def resume_probe_history(path, start_epoch, config):
    """Carry forward best-teacher selection without truncating existing probes."""
    best, stale = -float('inf'), 0
    if not os.path.isfile(path):
        raise FileNotFoundError('Resume requires the prior online_cluster_probe.jsonl: ' + path)
    with open(path) as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    epochs = [record['epoch'] for record in records]
    if epochs != sorted(set(epochs)) or any(epoch > start_epoch for epoch in epochs):
        raise ValueError('Probe history has duplicate, unordered, or newer epochs')
    for record in records:
        if record.get('encoder_role', 'student') != config.get('probe_encoder_role', 'student'):
            raise ValueError('Resume probe encoder role differs')
        # Different clustering backends may produce different partitions.
        # Preserve history but compare best scores within the active backend.
        if record.get('clustering_backend', 'sklearn_cpu') != config.get(
                'probe_clustering_backend', 'sklearn_cpu'):
            continue
        score = semantic_probe_score(record, config.get('selection_metrics', ('nmi', 'ari', 'acc')))
        if score > best + 1e-5:
            best, stale = score, 0
        else:
            stale += 1
    return best, stale


def _stable_int64(value):
    digest = hashlib.sha1(str(value).encode('utf-8')).digest()[:8]
    return int.from_bytes(digest, byteorder='big', signed=False) \
        & ((1 << 63) - 1)


def object_identity_keys(scan_ids, batch_ids):
    """Return stable scene and scan-local object identities for each object."""
    groups = batch_ids[:, 0].long()
    unique_groups = groups.unique(sorted=True)
    if len(scan_ids) != unique_groups.numel():
        raise ValueError('scan_ids and batch groups have different lengths')
    scene_keys = torch.empty_like(groups)
    object_uids = torch.empty_like(groups)
    for group, scan_id in zip(unique_groups.tolist(), scan_ids):
        positions = torch.nonzero(groups == group, as_tuple=False).flatten()
        scene_keys[positions] = _stable_int64(scan_id)
        for local_index, position in enumerate(positions.tolist()):
            object_uids[position] = _stable_int64(
                str(scan_id) + '::object::' + str(local_index))
    return scene_keys, object_uids


def validate_objective_family(objective_cfg, augmentation_cfg=None):
    """Make the pure joint-embedding contract executable, not documentary."""
    family = str(objective_cfg.get('objective_family', '')).strip().lower()
    if family != 'joint_embedding':
        return
    forbidden_weights = (
        'object_reconstruction_weight', 'edge_reconstruction_weight',
        'geometry_weight', 'shape_weight', 'layout_weight')
    violations = [key for key in forbidden_weights
                  if float(objective_cfg.get(key, 0.0)) != 0.0]
    loss_weights = objective_cfg.get('loss_weights', {})
    violations.extend(
        'loss_weights.' + key for key in (
            'object_reconstruction', 'edge_reconstruction', 'geometry',
            'shape', 'layout')
        if float(loss_weights.get(key, 0.0)) != 0.0)
    if bool(objective_cfg.get('masked_proxy', False)):
        violations.append('masked_proxy')
    if int(objective_cfg.get('structural_topology_k', 0)) <= 0:
        violations.append('structural_topology_k<=0')
    token_topology = objective_cfg.get('topology_masking_mode', 'edge_drop') == 'complementary_tokens'
    if token_topology:
        for key in ('student_object_mask_ratios', 'student_edge_mask_ratios'):
            ratios = objective_cfg.get(key, ())
            if len(ratios) != 2 or any(not 0 <= float(x) < 1 for x in ratios):
                violations.append(key)
        if objective_cfg.get('masked_edge_geometry_mode', 'none') != 'none':
            violations.append('token_jepa_requires_no_predictor_geometry')
        if objective_cfg.get('masked_edge_latent_prediction', False):
            violations.append('token_jepa_cannot_use_endpoint_predictor')
        if float(objective_cfg.get('structural_edge_drop_ratio', 0.0)) != 0:
            violations.append('token_jepa_keeps_all_graph_connections')
    elif float(objective_cfg.get('structural_edge_drop_ratio', 0.0)) <= 0:
        violations.append('structural_edge_drop_ratio<=0')
    # The simplified V4 path replaces learned latent predictors with direct
    # transferable-space targets. Require one valid joint-embedding route per
    # modality, rather than forcing two redundant losses to stay active.
    # Positive cross-student Barlow weights are valid standalone
    # joint-embedding routes and do not require teacher JEPA losses.
    barlow_alignment = objective_cfg.get('cross_view_alignment') == 'barlow_twins'
    if (float(objective_cfg.get('object_latent_weight', 0.0)) <= 0
            and float(objective_cfg.get(
                'object_raw_transport_weight', 0.0)) <= 0
            and not (barlow_alignment and float(loss_weights.get('object', 0.0)) > 0)):
        violations.append(
            'object_latent_weight<=0_without_object_raw_transport')
    if (float(objective_cfg.get('edge_latent_weight', 0.0)) <= 0
            and not bool(objective_cfg.get('edge_direct_invariant', False))
            and not (barlow_alignment and float(loss_weights.get('edge', 0.0)) > 0)):
        violations.append(
            'edge_latent_weight<=0_without_direct_edge_invariant')
    if float(objective_cfg.get('triplet_contrast_weight', 0.0)) != 0.0:
        violations.append('triplet_contrast_weight')
    if float(loss_weights.get('triplet', 0.0)) != 0.0:
        violations.append('loss_weights.triplet')
    semantic_group_weight = float(objective_cfg.get(
        'object_semantic_group_weight', 0.0))
    if semantic_group_weight > 0:
        # The semantic grouping route replaces instance-only object DINO and
        # InfoNCE. Keeping them active would reintroduce the same-class
        # repulsion and competing target spaces that this experiment removes.
        if float(loss_weights.get('object', 1.0)) != 0.0:
            violations.append(
                'loss_weights.object_with_object_semantic_group')
        if float(objective_cfg.get('object_contrast_weight', 0.0)) != 0.0:
            violations.append(
                'object_contrast_weight_with_object_semantic_group')
        if float(objective_cfg.get('object_neighbor_weight', 0.0)) != 0.0:
            violations.append(
                'object_neighbor_weight_with_object_semantic_group')
    augmentation_cfg = augmentation_cfg or {}
    student_crops = augmentation_cfg.get('student_local_crop_ratios', [
        augmentation_cfg.get('student_local_crop_ratio', 1.0)] * 2)
    teacher_crop = float(augmentation_cfg.get(
        'teacher_local_crop_ratio', 1.0))
    if (len(student_crops) != 2
            or any(not 0.0 < float(crop) < 1.0 for crop in student_crops)):
        violations.append('student_local_crop_ratio_not_local')
    if teacher_crop != 1.0:
        violations.append('teacher_local_crop_ratio!=1')
    if objective_cfg.get('direction_target_mode') == 'bbox_multilabel':
        if objective_cfg.get('direction_classifier_mode') not in ('mlp', 'raw_axes', 'dual_projector'):
            violations.append('bbox_direction_requires_multilabel_readout')
        if any(float(augmentation_cfg.get(key, 0.0)) != 0 for key in (
                'teacher_point_drop', 'teacher_jitter_std')):
            violations.append('bbox_direction_requires_clean_complete_teacher_geometry')
    if objective_cfg.get('direction_target_mode') == 'partial_order':
        if (objective_cfg.get('direction_classifier_mode') != 'cosine_axes'
                or not token_topology
                or objective_cfg.get('direction_supervise_masked_edges', False)
                or objective_cfg.get('cross_view_alignment') not in ('none', 'barlow_twins', 'dino')
                or any(float(objective_cfg.get(k, 0)) != 0 for k in (
                    'direction_vector_weight', 'direction_axis_weight',
                    'direction_equivariance_weight', 'edge_equivariant_dim'))):
            violations.append('invalid_partial_order_JEPA')
        if any(float(augmentation_cfg.get(key, 0.)) != 0 for key in (
                'teacher_point_drop', 'teacher_jitter_std')):
            violations.append('partial_order_requires_clean_teacher_geometry')
    teacher_policy = augmentation_cfg.get('teacher_view_policy', 'per_view')
    if objective_cfg.get('direction_classifier_mode') == 'raw_axes':
        if (not token_topology or objective_cfg.get('direction_target_mode') != 'bbox_multilabel'
                or not 0 < 2 * int(objective_cfg.get('direction_raw_axis_dim', 0)) < 512
                or float(objective_cfg.get('direction_axis_weight', 0)) <= 0
                or int(objective_cfg.get('edge_equivariant_dim', 0)) != 0
                or float(objective_cfg.get('direction_class_temperature', .1)) <= 0):
            violations.append('invalid_raw_direction_axes')
    if objective_cfg.get('direction_classifier_mode') == 'dual_projector':
        if (not token_topology or objective_cfg.get('direction_target_mode') != 'bbox_multilabel'
                or int(objective_cfg.get('direction_raw_axis_dim', 0)) != 0
                or int(objective_cfg.get('edge_equivariant_dim', 0)) != 0
                or int(objective_cfg.get('direction_axis_projector_dim',128)) < 2
                or int(objective_cfg.get('direction_axis_projector_hidden_dim',256)) < 2
                or float(objective_cfg.get('direction_axis_weight',0)) <= 0):
            violations.append('invalid_independent_direction_projectors')
    if teacher_policy not in ('per_view', 'shared_global'):
        violations.append('unknown_teacher_view_policy')
    if (teacher_policy == 'shared_global'
            and list(augmentation_cfg.get('rotation_degrees', [0.0, 0.0]))
            != [0.0, 0.0]):
        violations.append('shared_global_teacher_requires_no_rotation')
    if augmentation_cfg.get('student_mask_strategy', 'contiguous_crop') not in (
            'contiguous_crop', 'fps_groups', 'pointmae_patches'):
        violations.append('unknown_student_mask_strategy')
    if bool(objective_cfg.get('masked_edge_latent_prediction', False)):
        # This mode deliberately removes rotation-derived proxy supervision:
        # hidden edge semantics are inferred from topology plus retained pair
        # geometry, while world-frame direction remains present in the raw
        # transferable representation for downstream learning.
        rotation = augmentation_cfg.get('rotation_degrees', [0.0, 0.0])
        if list(rotation) != [0.0, 0.0]:
            violations.append('rotation_degrees!=[0,0]_for_topology_jepa')
        if not bool(objective_cfg.get('paired_edge_masking', False)):
            violations.append('paired_edge_masking=false')
        for key in ('direction_weight', 'direction_equivariance_weight',
                    'edge_feature_equivariance_weight',
                    'factorization_weight'):
            if float(objective_cfg.get(key, 0.0)) != 0.0:
                violations.append(key)
        if int(objective_cfg.get('edge_equivariant_dim', 0)) != 0:
            violations.append('edge_equivariant_dim')
    if violations:
        raise ValueError(
            'objective_family=joint_embedding forbids reconstruction or '
            'regression proxy objectives; disable: ' + ', '.join(violations))


def resolve_view_specs(augmentation_cfg, source_points):
    """Resolve separate student crops/output sizes and a global teacher size."""
    crops = augmentation_cfg.get('student_local_crop_ratios', [
        augmentation_cfg.get('student_local_crop_ratio', 1.0)] * 2)
    if len(crops) != 2 or any(not 0.0 < float(crop) <= 1.0 for crop in crops):
        raise ValueError('student_local_crop_ratios must contain two ratios in (0,1]')
    legacy_points = augmentation_cfg.get('view_num_points')
    if augmentation_cfg.get('student_resample', True):
        student_points = [legacy_points, legacy_points]
    else:
        student_points = [max(1, int(round(source_points * float(crop)))) for crop in crops]
    teacher_points = augmentation_cfg.get('teacher_num_points', legacy_points)
    if teacher_points is not None and (
            isinstance(teacher_points, bool) or int(teacher_points) != teacher_points
            or int(teacher_points) < 1):
        raise ValueError('teacher_num_points must be a positive integer')
    return [float(crop) for crop in crops], student_points, teacher_points


def zrot(angle, device, dtype):
    c, s = torch.cos(angle), torch.sin(angle)
    zero = torch.zeros((), device=device, dtype=dtype)
    one = torch.ones((), device=device, dtype=dtype)
    return torch.stack((torch.stack((c, -s, zero)),
                        torch.stack((s, c, zero)),
                        torch.stack((zero, zero, one))))


def local_point_crop(xyz, local_crop_ratio, point_masker=None, output_num_points=None):
    """Crop before BOTH object and relation encoders receive a student view."""
    if not 0.0 < local_crop_ratio <= 1.0:
        raise ValueError('local_crop_ratio must be in (0,1]')
    if local_crop_ratio == 1.0:
        return resample_points(
            xyz.transpose(1, 2), output_num_points).transpose(1, 2).contiguous()
    if point_masker is not None:
        mask_kwargs = ({'output_points': output_num_points}
                       if output_num_points is not None else {})
        masked, _ = point_masker(
            xyz.transpose(1, 2).contiguous(),
            mask_ratio=1.0 - local_crop_ratio, **mask_kwargs)
        return masked.transpose(1, 2).contiguous()
    visible = min(max(int(round(xyz.shape[1] * local_crop_ratio)), 2),
                  xyz.shape[1])
    directions = torch.randn(xyz.shape[0], 3, device=xyz.device, dtype=xyz.dtype)
    directions = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    scores = (xyz[..., :3] * directions[:, None]).sum(-1)
    local_indices = scores.topk(visible, dim=1).indices
    if output_num_points is None:
        sample = torch.randint(visible, (xyz.shape[0], xyz.shape[1]), device=xyz.device)
        chosen = torch.gather(local_indices, 1, sample)
    else:
        chosen = resample_point_indices(local_indices, output_num_points)
    return torch.gather(xyz, 1, chosen[..., None].expand(-1, -1, xyz.shape[-1]))


def view_object_descriptor(reference_descriptor, visible_local_xyz, world_centers):
    """11D = public center3 + visible pre-jitter shape8; no complete-shape bypass."""
    if (visible_local_xyz.ndim != 3 or visible_local_xyz.shape[-1] != 3
            or reference_descriptor.shape != (len(visible_local_xyz), 11)
            or world_centers.shape != (len(visible_local_xyz), 3)):
        raise ValueError('Expected visible[N,P,3], reference[N,11], public centers[N,3]')
    dims = visible_local_xyz.amax(1) - visible_local_xyz.amin(1)
    return torch.cat((world_centers,
                      visible_local_xyz.std(dim=1, unbiased=False),
                      dims, dims.prod(-1, keepdim=True),
                      dims.amax(-1, keepdim=True)), dim=-1)


def make_view(obj_points, descriptor, scene_angle, scene_center,
              scale_range=(0.95, 1.05), point_drop=0.15, jitter_std=0.01,
              local_crop_ratio=1.0, point_masker=None, output_num_points=None,
              return_point_offsets=False):
    """Create one semantic-preserving multi-view scene augmentation.

    The rigid transform and scale are shared by the whole scene. Point
    dropout and jitter operate inside each object and never alter edge
    indices or object identities.
    """
    # obj_points: N,C,P; descriptor centers are in world coordinates.
    xyz = obj_points.transpose(1, 2).contiguous().clone()
    R = zrot(scene_angle, xyz.device, xyz.dtype)
    if scale_range is None:
        scene_scale = torch.ones((), device=xyz.device, dtype=xyz.dtype)
    else:
        scene_scale = torch.empty((), device=xyz.device, dtype=xyz.dtype).uniform_(*scale_range)
    xyz[..., :3] = torch.matmul(xyz[..., :3], R.t()) * scene_scale
    xyz = local_point_crop(xyz, local_crop_ratio, point_masker, output_num_points)
    visible_local_xyz = xyz[..., :3].clone()
    if jitter_std > 0:
        object_scale = (xyz[..., :3].amax(1) - xyz[..., :3].amin(1)).norm(dim=-1).clamp_min(1e-3)
        noise = torch.randn_like(xyz[..., :3]) * (jitter_std * object_scale[:, None, None])
        xyz[..., :3] = xyz[..., :3] + noise
    if point_drop > 0:
        keep = torch.rand(xyz.shape[:2], device=xyz.device) >= point_drop
        keep[:, 0] = True
        keep_idx = torch.multinomial(keep.float(), xyz.shape[1], replacement=True)
        xyz = torch.gather(xyz, 1, keep_idx[..., None].expand(-1, -1, xyz.shape[-1]))
    # Input objects are zero-centered by the dataset. Restore that invariant
    # after stochastic jitter/resampling so augmentation noise cannot masquerade
    # as an object translation.
    point_offsets = xyz[..., :3].mean(1)
    xyz[..., :3] -= point_offsets[:, None]
    desc = descriptor.clone()
    desc[:, :3] = torch.matmul(desc[:, :3] - scene_center, R.t()) * scene_scale + scene_center
    # Public centers follow the scene transform; private shape statistics use
    # only retained pre-jitter points (teacher1024, students205), not hidden
    # complete-object descriptor fields.
    desc = view_object_descriptor(descriptor, visible_local_xyz, desc[:, :3])
    output = (xyz.transpose(1, 2).contiguous(), desc)
    return (*output, point_offsets) if return_point_offsets else output


def make_batched_view(obj_points, descriptor, batch_ids, scene_angles,
                      scale_range=(0.95, 1.05), point_drop=0.15,
                      jitter_std=0.01, scene_scales=None,
                      local_crop_ratio=1.0, point_masker=None, output_num_points=None,
                      return_point_offsets=False):
    """Vectorized augmentation for a batch of independent scene graphs."""
    xyz = obj_points.transpose(1, 2).contiguous().clone()
    sid = batch_ids[:, 0].long()
    num_scenes = int(scene_angles.shape[0])
    centers = torch.stack([descriptor[sid == i, :3].mean(0)
                           for i in range(num_scenes)])
    if scene_scales is not None:
        scales = scene_scales.to(device=xyz.device, dtype=xyz.dtype)
    elif scale_range is None:
        scales = torch.ones(num_scenes, device=xyz.device, dtype=xyz.dtype)
    else:
        scales = torch.empty(num_scenes, device=xyz.device,
                             dtype=xyz.dtype).uniform_(*scale_range)
    object_angles = scene_angles[sid]
    object_scales = scales[sid]
    c, s = torch.cos(object_angles), torch.sin(object_angles)
    x, y = xyz[..., 0].clone(), xyz[..., 1].clone()
    xyz[..., 0] = (c[:, None] * x - s[:, None] * y) * object_scales[:, None]
    xyz[..., 1] = (s[:, None] * x + c[:, None] * y) * object_scales[:, None]
    xyz[..., 2] = xyz[..., 2] * object_scales[:, None]
    xyz = local_point_crop(xyz, local_crop_ratio, point_masker, output_num_points)
    visible_local_xyz = xyz[..., :3].clone()
    if jitter_std > 0:
        object_scale = (xyz[..., :3].amax(1) - xyz[..., :3].amin(1)).norm(dim=-1).clamp_min(1e-3)
        xyz[..., :3].add_(torch.randn_like(xyz[..., :3]) *
                          (jitter_std * object_scale[:, None, None]))
    if point_drop > 0:
        keep = torch.rand(xyz.shape[:2], device=xyz.device) >= point_drop
        keep[:, 0] = True
        # Resample from retained points instead of inserting artificial
        # centroid points, which can bias FPS anchors toward the object center.
        keep_idx = torch.multinomial(keep.float(), xyz.shape[1], replacement=True)
        xyz = torch.gather(xyz, 1, keep_idx[..., None].expand(-1, -1, xyz.shape[-1]))
    point_offsets = xyz[..., :3].mean(1)
    xyz[..., :3] -= point_offsets[:, None]
    desc = descriptor.clone()
    centered = desc[:, :3] - centers[sid]
    dx, dy = centered[:, 0], centered[:, 1]
    desc[:, 0] = (c * dx - s * dy) * object_scales + centers[sid, 0]
    desc[:, 1] = (s * dx + c * dy) * object_scales + centers[sid, 1]
    desc[:, 2] = centered[:, 2] * object_scales + centers[sid, 2]
    desc = view_object_descriptor(descriptor, visible_local_xyz, desc[:, :3])
    output = (xyz.transpose(1, 2).contiguous(), desc)
    return (*output, point_offsets) if return_point_offsets else output


def make_pointmae_batched_view(object_encoder, obj_points, descriptor, batch_ids,
                             scene_angles, scene_scales, mask_ratio=.8,
                             jitter_std=.005, mask_type='rand',
                             precomputed_full=None, precomputed_groups=None):
    """Native FPS/KNN patches, explicit visible-token input and matching GRF.

    Keep the actual visible patch neighborhoods for the Transformer. Flatten
    those SAME neighborhoods for relation-field evidence; never regroup a
    205-point crop or fill removed points back up to 1024.
    """
    if precomputed_full is not None and jitter_std == 0.:
        full, clean_desc, full_offsets = precomputed_full
        clean = full
    else:
        full, full_desc, full_offsets = make_batched_view(
            obj_points, descriptor, batch_ids, scene_angles, scene_scales=scene_scales,
            point_drop=0., jitter_std=jitter_std, local_crop_ratio=1.,
            output_num_points=obj_points.shape[-1], return_point_offsets=True)
        if jitter_std == 0.:
            clean, clean_desc = full, full_desc
        else:
            clean, clean_desc, _ = make_batched_view(
                obj_points, descriptor, batch_ids, scene_angles, scene_scales=scene_scales,
                point_drop=0., jitter_std=0., local_crop_ratio=1.,
                output_num_points=obj_points.shape[-1], return_point_offsets=True)
    patch_view = object_encoder.prepare_patch_view(
        full, mask_ratio, mask_type, precomputed_groups=precomputed_groups)
    clean_visible = clean.transpose(1, 2).gather(
        1, patch_view['point_indices'][..., None].expand(-1, -1, 3))
    local = patch_view['points']
    crop_offset = local.mean(-1)
    local = local - crop_offset[:, :, None]
    desc = view_object_descriptor(descriptor, clean_visible, clean_desc[:, :3])
    return local, desc, full_offsets + crop_offset, patch_view


def save_state(path, pretrainer, optimizer, epoch, iteration, config):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Keep explicit transferable fields for the exporter and one complete
    # wrapper state for an exact resume (including all EMA projectors,
    # prototypes, centers and BatchNorm buffers).
    state = {
        "student_head": pretrainer.student_head.state_dict(),
        "student_object_encoder": (pretrainer.student_object.state_dict()
                                   if pretrainer.student_object is not None else None),
        "student_mmg": (pretrainer.student_mmg.state_dict()
                        if pretrainer.student_mmg is not None else None),
        "student_obj_mlp": (pretrainer.student_obj_mlp.state_dict()
                            if pretrainer.student_obj_mlp is not None else None),
        "student_rel_proj": (pretrainer.student_rel_proj.state_dict()
                             if pretrainer.student_rel_proj is not None else None),
        "teacher_head": pretrainer.teacher_head.state_dict(),
        "teacher_object_encoder": (pretrainer.teacher_object.state_dict()
                                   if pretrainer.teacher_object is not None else None),
        "teacher_mmg": (pretrainer.teacher_mmg.state_dict()
                        if pretrainer.teacher_mmg is not None else None),
        "teacher_obj_mlp": (pretrainer.teacher_obj_mlp.state_dict()
                            if pretrainer.teacher_obj_mlp is not None else None),
        "teacher_rel_proj": (pretrainer.teacher_rel_proj.state_dict()
                             if pretrainer.teacher_rel_proj is not None else None),
        "probe_encoder_role": config.get('training', {}).get('probe_encoder_role', 'student'),
        "teacher_mmg_alpha": current_mmg_context_alpha(pretrainer.teacher_mmg),
        "student_edge_invariant": pretrainer.student_edge_invariant.state_dict(),
        "student_direction": pretrainer.student_direction.state_dict(),
        "pretrainer": pretrainer.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "iteration": iteration,
        "pretrain_config": config,
        "rng_state": capture_rng_state(),
    }
    # Keep the previous complete latest/best if serialization is interrupted.
    fd, temporary = tempfile.mkstemp(prefix='.' + os.path.basename(path) + '.',
                                     suffix='.tmp', dir=os.path.dirname(path))
    os.close(fd)
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    if (os.path.basename(path) == 'best_cluster_probe.pt'
            and config.get('training', {}).get('probe_encoder_role') == 'teacher'):
        alias = os.path.join(os.path.dirname(path), 'best_teacher_probe.pt')
        if os.path.lexists(alias):
            os.unlink(alias)
        os.symlink('best_cluster_probe.pt', alias)


def save_epoch_checkpoints(directory, pretrainer, optimizer, epoch, iteration,
                           config, total_epochs, save_every, keep_latest=False):
    """Latest at each completed epoch; immutable periodic full-state snapshots."""
    if save_every < 1:
        raise ValueError('save_every must be positive')
    latest = os.path.join(directory, 'latest.pt')
    if keep_latest:
        save_state(latest, pretrainer, optimizer, epoch, iteration, config)
    if epoch % save_every == 0 or epoch == total_epochs:
        snapshot = os.path.join(directory, 'epoch_%03d.pt' % epoch)
        if not keep_latest:
            save_state(snapshot, pretrainer, optimizer, epoch, iteration, config)
        else:
            # Atomic replacement of latest creates a new inode next epoch;
            # this hard link remains an independent historical snapshot.
            fd, temporary = tempfile.mkstemp(prefix='.epoch_link.', dir=directory)
            os.close(fd)
            os.unlink(temporary)
            try:
                os.link(latest, temporary)
                os.replace(temporary, snapshot)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)


def clustering_accuracy(labels, assignments):
    """Permutation-invariant clustering accuracy via Hungarian matching."""
    table = contingency_matrix(labels, assignments)
    rows, columns = linear_sum_assignment(-table)
    return float(table[rows, columns].sum() / max(len(labels), 1))


def feature_health(features, backend='sklearn_cpu'):
    """Scale-independent diagnostics that make collapse visible in the log."""
    if backend == 'torch_cuda':
        from src.pretrain.gpu_clustering import feature_health_cuda
        return feature_health_cuda(features)
    x = normalize(np.asarray(features, dtype=np.float64))
    centered = x - x.mean(0, keepdims=True)
    covariance = centered.T @ centered / max(len(x) - 1, 1)
    eigenvalues = np.linalg.eigvalsh(covariance).clip(min=0)
    mass = eigenvalues.sum()
    if mass > 0:
        probabilities = eigenvalues / mass
        effective_rank = float(np.exp(
            -(probabilities * np.log(probabilities + 1e-12)).sum()))
    else:
        effective_rank = 0.0
    max_rank = max(min(len(x) - 1, x.shape[1]), 1)
    if len(x) > 1:
        summed = x.sum(0)
        mean_pairwise_cosine = float(
            (summed @ summed - len(x)) / (len(x) * (len(x) - 1)))
    else:
        mean_pairwise_cosine = 1.0
    return {
        'mean_dimension_std': float(centered.std(0).mean()),
        'effective_rank': effective_rank,
        'effective_rank_ratio': float(effective_rank / max_rank),
        'mean_pairwise_cosine': mean_pairwise_cosine,
    }


def cluster_metrics(features, labels, seed, backend='sklearn_cpu'):
    """Fit clusters without labels; use GT only to score their assignment."""
    if backend not in ('sklearn_cpu', 'torch_cuda'):
        raise ValueError('Unknown probe clustering backend: '+str(backend))
    features = normalize(np.asarray(features, dtype=np.float32))
    labels = np.asarray(labels, dtype=np.int64)
    classes = np.unique(labels)
    if len(features) < 2 or len(classes) < 2:
        return {'status': 'insufficient_classes', 'samples': int(len(labels)),
                'classes': int(len(classes)), 'class_ids': classes.tolist()}
    if backend == 'torch_cuda':
        from src.pretrain.gpu_clustering import minibatch_kmeans
        assignments, clustering_info = minibatch_kmeans(
            features, len(classes), seed=seed, n_init=10, max_iter=200,
            batch_size=min(4096,len(features)), reassignment_ratio=.01)
    else:
        kmeans = MiniBatchKMeans(
            n_clusters=len(classes), random_state=seed, n_init=10,
            max_iter=200, batch_size=min(4096, len(features)),
            reassignment_ratio=0.01)
        assignments = kmeans.fit_predict(features)
        clustering_info = dict(clustering_backend=backend,clustering_device='cpu',
            clustering_algorithm='minibatch_kmeans',n_steps=kmeans.n_steps_)
    result = {
        'status': 'ok',
        'samples': int(len(labels)),
        'classes': int(len(classes)),
        'class_ids': classes.tolist(),
        'ari': float(adjusted_rand_score(labels, assignments)),
        'nmi': float(normalized_mutual_info_score(
            labels, assignments, average_method='arithmetic')),
        'acc': clustering_accuracy(labels, assignments),
    }
    result.update(clustering_info)
    result.update(feature_health(features,backend=backend))
    return result


def acceptance_report(probe, gates):
    """Apply absolute semantic/health gates to raw transferable embeddings."""
    if not gates or probe.get('probe_status') != 'ok':
        return None
    object_metrics = probe.get('object_post_mmg', {})
    edge_metrics = probe.get('edge_post_mmg', {})
    object_post = object_metrics.get('nmi')
    object_pre = probe.get('object_pre', {}).get('nmi')
    checks = {}
    for prefix, metrics in (('object_post_mmg', object_metrics),
                            ('edge_post_mmg', edge_metrics)):
        for metric in ('nmi', 'ari', 'acc'):
            gate_name = f'{prefix}_{metric}_min'
            if metrics.get(metric) is not None and gate_name in gates:
                checks[f'{prefix}_{metric}'] = (
                    metrics[metric] >= gates[gate_name])
    if (object_post is not None and object_pre is not None and
            'object_post_minus_pre_nmi_min' in gates):
        checks['object_post_minus_pre_nmi'] = (
            object_post - object_pre >=
            gates['object_post_minus_pre_nmi_min'])
    return {
        'checks': checks,
        'passed_current_seed': bool(checks) and all(checks.values()),
        'three_seed_confirmation_required': bool(
            gates.get('three_seed_confirmation_required', False)),
    }


def semantic_probe_score(probe, metrics=('nmi', 'ari', 'acc')):
    """Checkpoint score using selected clustering metrics and MMG preservation."""
    values = []
    for group in ('object_post_mmg', 'edge_post_mmg'):
        group_metrics = probe.get(group, {})
        values.extend(group_metrics[name] for name in metrics
                      if group_metrics.get(name) is not None)
    if not values:
        return -float('inf')
    score = float(np.mean(values))
    object_post = probe.get('object_post_mmg', {}).get('nmi')
    object_pre = probe.get('object_pre', {}).get('nmi')
    if object_post is not None and object_pre is not None:
        score -= max(object_pre - object_post, 0.0)
    return score


def summarize_training_metrics(logs, objective_cfg, effective_weights=None):
    """Display active component losses BEFORE their training weights.

    `loss` remains the actual total objective optimized by the model.
    """
    weights = (objective_cfg.get('loss_weights', {}) if effective_weights is None
               else effective_weights)
    family = objective_cfg.get('cross_view_alignment', 'dino')
    prefix = 'barlow' if family == 'barlow_twins' else 'dino'
    result = {'loss': float(logs['loss'])}
    for key in ('amsa_spectral_loss', 'tssa_spectral_loss', 'tssa_pre_edge_vcr',
                'tssa_post_edge_variance', 'tssa_post_edge_covariance'):
        if key in logs:
            result[key] = float(logs[key])
    for key in ('dino_edge_curriculum_hard_fraction', 'dino_edge_easy_pairs',
                'dino_edge_hard_selected_pairs', 'dino_edge_selected_pairs',
                'teacher_mmg_residual_weight'):
        if key in logs:
            result[key] = float(logs[key])
    for source, name, key, default in (
            ('object_post', f'{prefix}_object', 'object', 1.0),
            ('object_raw_dino', 'dino_object_raw', 'object_raw_dino', 0.0),
            ('edge_invariant', f'{prefix}_relation', 'edge', 1.0),
            ('edge_raw_dino', 'dino_relation_raw', 'edge_raw_dino', 0.0),
            ('object_latent_prediction', 'jepa_object', 'object_latent',
             objective_cfg.get('object_latent_weight', 0.0)),
            ('edge_latent_prediction', 'jepa_relation', 'edge_latent',
             objective_cfg.get('edge_latent_weight', 0.0)),
            ('edge_pre_latent_prediction', 'jepa_relation_pre', 'edge_pre_latent',
             objective_cfg.get('edge_pre_latent_weight', 0.0)),
            ('object_pre', 'object_pre', 'object_pre', objective_cfg.get('object_pre_weight', 0.5)),
            ('object_raw_transport', 'object_raw_transport', 'object_raw_transport', objective_cfg.get('object_raw_transport_weight', 0.0)),
            ('object_local_retention', 'object_local', 'object_local', objective_cfg.get('object_local_weight', 0.0)),
            ('object_contrast', 'object_contrast', 'object_contrast', objective_cfg.get('object_contrast_weight', 0.0)),
            ('edge_contrast', 'relation_contrast', 'edge_contrast', objective_cfg.get('edge_contrast_weight', 0.0)),
            ('variance', 'variance', 'variance', objective_cfg.get('variance_weight', 1.0)),
            ('covariance', 'covariance', 'covariance', objective_cfg.get('covariance_weight', 0.04)),
            ('raw_variance', 'raw_variance', 'raw_variance', objective_cfg.get('raw_variance_weight', 10.0)),
            ('raw_vcr_variance', 'raw_vcr_variance', 'raw_vcr_variance', objective_cfg.get('raw_vcr_variance_weight', 0.0)),
            ('raw_vcr_covariance', 'raw_vcr_covariance', 'raw_vcr_covariance', objective_cfg.get('raw_vcr_covariance_weight', 0.0)),
            ('intra_scene_energy', 'intra_scene_energy', 'intra_scene_energy', objective_cfg.get('intra_scene_energy_weight', 0.0)),
            ('raw_mean_anchor', 'raw_mean_anchor', 'raw_mean_anchor', objective_cfg.get('raw_mean_anchor_weight', 0.0))):
        weight = float(weights.get(key, default))
        if weight != 0.0 and source in logs:
            result[name] = float(logs[source])
    if objective_cfg.get('object_jepa_scope', 'masked') == 'all':
        result['jepa_object'] = float(logs['object_latent_prediction_unweighted'])
        result['jepa_object_masked'] = float(logs['object_latent_masked'])
        result['jepa_object_visible'] = float(logs['object_latent_visible'])
    if float(weights.get('object_pre_latent', objective_cfg.get('object_pre_latent_weight', 0.0))) > 0:
        result['jepa_object_pre'] = float(logs['object_pre_latent_prediction'])
    if objective_cfg.get('direction_target_mode') == 'partial_order':
        direction_weight = float(logs.get('direction_weight_applied', 0.))
        if direction_weight > 0:
            result['direction_order_hinge'] = float(logs['direction_order_hinge'])
    elif float(weights.get('direction', objective_cfg.get('direction_weight', 0.0))) > 0:
        if float(objective_cfg.get('direction_class_weight', .5)) > 0:
            name = ('direction_bce' if objective_cfg.get('direction_target_mode') == 'bbox_multilabel'
                    else 'direction_class')
            result[name] = float(logs.get('direction_class_unweighted', logs['direction_class']))
        if float(objective_cfg.get('direction_vector_weight', 1.0)) > 0:
            result['direction_vector'] = float(logs.get('direction_vector_unweighted', logs['direction_vector']))
        if float(objective_cfg.get('direction_axis_weight', 0.0)) > 0:
            for axis in ('x', 'y'):
                result['direction_axis_' + axis] = float(logs['direction_axis_' + axis + '_unweighted'])
    return result


def summarize_console_train_metrics(logs, objective_cfg, effective_weights=None):
    """Compact console readout: total loss + primary JEPA and DINO losses only.

    Regularizers, masked/visible sub-breakdowns and pair counts are logged to
    train_metrics_detail.jsonl and jepa_diagnostics.jsonl instead.
    """
    weights = (objective_cfg.get('loss_weights', {}) if effective_weights is None
               else effective_weights)
    family = objective_cfg.get('cross_view_alignment', 'dino')
    result = {'loss': float(logs['loss'])}
    if float(weights.get('object_latent', objective_cfg.get('object_latent_weight', 0.0))) != 0.0:
        key = ('object_latent_prediction_unweighted'
               if objective_cfg.get('object_jepa_scope', 'masked') == 'all'
               and 'object_latent_prediction_unweighted' in logs
               else 'object_latent_prediction')
        if key in logs:
            result['jepa_object'] = float(logs[key])
    if float(weights.get('edge_latent', objective_cfg.get('edge_latent_weight', 0.0))) != 0.0:
        if 'edge_latent_prediction' in logs:
            result['jepa_relation'] = float(logs['edge_latent_prediction'])
    if float(weights.get('object_pre', objective_cfg.get('object_pre_weight', 0.0))) != 0.0:
        if 'object_pre' in logs:
            result['object_pre'] = float(logs['object_pre'])
    if family == 'dino':
        # Always surface DINO losses when DINO alignment is configured (0.0
        # while dino_schedule is waiting before start_epoch).
        result['dino_object'] = float(logs.get('object_post', 0.0))
        if (float(objective_cfg.get('object_raw_dino_weight', 0.0)) > 0.0
                or float(objective_cfg.get('loss_weights', {}).get('object_raw_dino', 0.0)) > 0.0):
            result['dino_object_raw'] = float(logs.get('object_raw_dino', 0.0))
        result['dino_relation'] = float(logs.get('edge_invariant', 0.0))
        if (float(objective_cfg.get('edge_raw_dino_weight', 0.0)) > 0.0
                or float(objective_cfg.get('loss_weights', {}).get('edge_raw_dino', 0.0)) > 0.0):
            result['dino_relation_raw'] = float(logs.get('edge_raw_dino', 0.0))
    elif family == 'barlow_twins':
        if float(weights.get('object', 0.0)) != 0.0 and 'object_post' in logs:
            result['barlow_object'] = float(logs['object_post'])
        if float(weights.get('edge', 0.0)) != 0.0 and 'edge_invariant' in logs:
            result['barlow_relation'] = float(logs['edge_invariant'])
    if objective_cfg.get('direction_target_mode') == 'partial_order':
        if float(logs.get('direction_weight_applied', 0.0)) > 0.0:
            result['direction_order_hinge'] = float(logs['direction_order_hinge'])
    elif float(weights.get('direction', objective_cfg.get('direction_weight', 0.0))) > 0.0:
        if 'direction' in logs:
            result['direction'] = float(logs['direction'])
    return result


def summarize_probe_metrics(probe):
    """Summarize clustering and the TSSA Edge collapse checks."""
    result = {'epoch': probe.get('epoch'),
              'clustering_backend': probe.get('clustering_backend', 'sklearn_cpu')}
    if 'tssa_teacher_diagnostics' in probe:
        edge = probe.get('edge_post_mmg', {})
        for source, name in (('mean_pairwise_cosine', 'post_edge_cos'),
                             ('effective_rank', 'post_edge_effective_rank')):
            if source in edge:
                result[name] = edge[source]
    if probe.get('all_feature_spaces', False) or probe.get('post_only', False):
        result['evaluation_scope'] = probe.get('evaluation_scope', 'held_out')
        for source, name in [('object_post_mmg', 'object'), ('edge_post_mmg', 'edge'),
                             ('edge_semantic_invariant_post_mmg', 'semantic'),
                             ('edge_directional_post_mmg', 'direction')]:
            for metric in ('nmi', 'ari'):
                value = probe.get(source, {}).get(metric)
                if value is not None:
                    result[f'{name}_{metric}'] = value
        return result
    edge_groups = probe.get('direction_classifier_mode') in ('dual_projector', 'cosine_axes', 'raw_axes')
    groups = ((('object_post_mmg', 'object'),
               ('edge_post_mmg', 'relation'),
               ('edge_directional_post_mmg', 'direction'),
               ('edge_semantic_invariant_post_mmg', 'semantic')) if edge_groups else
              (('object_post_mmg', 'object'), ('edge_post_mmg', 'relation')))
    for source, name in groups:
        group = probe.get(source, {})
        for metric in ('nmi', 'ari'):
            if group.get(metric) is not None:
                result[f'{name}_{metric}'] = group[metric]
    if probe.get('direction_learning_enabled', False) and not edge_groups:
        if probe.get('direction_target_mode') == 'bbox_multilabel':
            for axis in ('x', 'y'):
                group = probe.get('edge_direction_axis_' + axis + '_post_mmg', {})
                for metric in ('nmi', 'ari'):
                    if group.get(metric) is not None:
                        result[f'direction_{axis}_{metric}'] = group[metric]
        else:
            group = probe.get('edge_directional_post_mmg', {})
            for metric in ('nmi', 'ari'):
                if group.get(metric) is not None:
                    result[f'direction_{metric}'] = group[metric]
    return result


def save_feature_space_probe(run_dir, probe):
    """Persist evaluated spaces only; never fabricate skipped pre/fusion metrics."""
    if not (probe.get('all_feature_spaces', False) or probe.get('post_only', False)):
        return
    record = {key: probe.get(key) for key in (
        'epoch', 'encoder_role', 'evaluation_scope', 'validation_scenes',
        'full_validation_split', 'clustering_backend', 'pretraining_includes_evaluation_split')}
    if probe.get('post_only', False):
        record['evaluated_feature_spaces'] = ['post']
        record['feature_spaces'] = {
            'object': {'post': probe['object_post_mmg']},
            'edge': {'post': probe['edge_post_mmg']}}
    else:
        record['fusion_alpha'] = probe.get('fusion_alpha')
        record['feature_spaces'] = {
            'object': {name: probe[key] for name, key in (
                ('pre', 'object_pre'), ('post', 'object_post_mmg'), ('fused', 'object_fused_mmg'))},
            'edge': {name: probe[key] for name, key in (
                ('pre', 'edge_pre'), ('post', 'edge_post_mmg'), ('fused', 'edge_fused_mmg'))}}
    append_jsonl(os.path.join(run_dir, 'online_feature_spaces.jsonl'), record)


def direction_axis_probe_groups(bits):
    """Independent GT axis groups, bits ordered left/right/front/behind.

    A right+front edge enters BOTH probes instead of being discarded. Labels
    score clusters only and never enter the self-supervised encoders/targets.
    """
    return {axis: (pair.sum(-1) == 1, pair.long().argmax(-1))
            for axis, pair in (('x', bits[:, :2]), ('y', bits[:, 2:]))}


@torch.no_grad()
def relation_probe(pre, wrapper, max_val_scenes=-1, max_edges=-1, seed=2020,
                   encoder_role='student', raw_only=False,
                   disable_mmg_residual=False, clustering_backend='sklearn_cpu',
                   all_feature_spaces=False, evaluation_in_training=False,
                   post_only=False):
    """Unsupervised clustering on the complete validation split.

    Ground-truth labels are never used to fit the clusters. They are used only
    after clustering for ARI, NMI and permutation-invariant Hungarian ACC.
    Predicate ARI/NMI/ACC use strictly single-label positive edges because one
    sample cannot have multiple ground-truth cluster identities. Multi-label
    and unlabeled edge counts remain explicit in the report. The optional
    independent X/Y direction probes retain an edge in each annotated axis,
    including edges with both horizontal and longitudinal direction labels.
    """
    if encoder_role not in ('student', 'teacher'):
        raise ValueError('Probe encoder_role must be student or teacher')
    from functools import partial
    cluster = partial(cluster_metrics,backend=clustering_backend)
    modules = {name: getattr(pre, encoder_role + '_' + name) for name in (
        'head', 'object', 'mmg', 'obj_mlp', 'rel_proj',
        'object_post', 'edge_invariant')}
    mmg = modules['mmg']
    if post_only and (all_feature_spaces or not raw_only or not disable_mmg_residual):
        raise ValueError('Post-only probe requires raw-only features, residual disabled, and all-space probe off')
    if all_feature_spaces and (not disable_mmg_residual or not raw_only
                              or mmg is None or not mmg.residual_enabled):
        raise ValueError('All-space probes require raw-only evaluation of a residual MMG with residual disabled')
    if disable_mmg_residual and mmg is None:
        raise ValueError('Pure post-MMG probe requires an MMG encoder')
    original_residual_enabled = getattr(mmg, 'residual_enabled', False)
    training_context_alpha = current_mmg_context_alpha(mmg)
    residual_applied = bool(original_residual_enabled and not disable_mmg_residual)
    feature_source = ('mmg_residual_output' if residual_applied else
                      'raw_post_mmg_no_residual')
    dataset = wrapper.dataset_valid
    original_dataset_settings = (dataset.max_edges,
                                 dataset.preserve_positive_edges)
    dataset.max_edges = max_edges
    dataset.preserve_positive_edges = True
    val_batch_size = 1 if max_val_scenes > 0 else 32
    val_loader = DataLoader(wrapper.dataset_valid, batch_size=val_batch_size, shuffle=False,
                             num_workers=0, collate_fn=collate_fn_mmg)
    object_pre, object_post, object_projected, object_labels = [], [], [], []
    edge_post, edge_projected, edge_labels = [], [], []
    object_fused, edge_pre, edge_fused = [], [], []
    spectral_probe = []
    tssa_settings = getattr(pre, 'tssa_settings', None) if encoder_role == 'teacher' else None
    semantic_edge_post, semantic_edge_projected, semantic_edge_labels = [], [], []
    direction_post, direction_projected, direction_labels = [], [], []
    axis_probe_enabled = getattr(pre, 'direction_target_mode', 'dominant_axis') in ('bbox_multilabel', 'partial_order')
    axis_features = {axis: [] for axis in ('x', 'y')}
    axis_projected_features = {axis: [] for axis in ('x','y')}
    dual_axis = getattr(pre,'direction_classifier_mode','') == 'dual_projector'
    direction_projector = getattr(pre, encoder_role + '_direction', None) if dual_axis else None
    axis_labels = {axis: [] for axis in ('x', 'y')}
    object_local_cosine = []
    scene_count = candidate_edges = unlabeled_edges = 0
    single_label_edges = multi_label_edges = 0
    semantic_single_label_edges = directional_edges = 0
    relation_names = list(dataset.relationNames)
    direction_names = ('left', 'right', 'front', 'behind')
    direction_columns = [relation_names.index(name)
                         for name in direction_names]
    # Validation sampling is stochastic in the legacy dataset. Preserve all
    # RNG streams so each epoch sees the same evaluation point samples without
    # perturbing subsequent training augmentation.
    python_rng = random.getstate()
    numpy_rng = np.random.get_state()
    torch_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        # Evaluation-only switch: bypass BOTH pre+post fusion and its extra
        # LayerNorm. Always restore before training or saving a checkpoint.
        if disable_mmg_residual:
            mmg.residual_enabled = False
        for index, items in enumerate(val_loader):
            if max_val_scenes > 0 and index >= max_val_scenes:
                break
            obj, gt_obj, gt_rel, edges, desc, batch_ids, scan_ids = \
                wrapper.data_processing_val(items)
            if obj.numel() == 0:
                continue
            scene_count += len(scan_ids)
            edge_input = edges.t().contiguous().long()
            rel_out, _, global_obj = pre.encode(
                modules['head'], obj, edge_input, desc, batch_ids,
                modules['mmg'], modules['obj_mlp'], modules['rel_proj'],
                modules['object'])
            if tssa_settings is not None:
                graphs = amsa.SpectralGraphs(batch_ids, edge_input)
                _, _, stats = tssa.teacher_targets(
                    graphs, desc[:, :3], rel_out['object_pre'], global_obj,
                    rel_out['edge_pre'], rel_out['relation'], tssa_settings)
                spectral_probe.append(stats)
            if not post_only:
                object_pre.append(rel_out['object_pre'].float().cpu())
            object_post.append(global_obj.float().cpu())
            object_projected.append(
                (global_obj if raw_only else modules['object_post'](global_obj)).float().cpu())
            object_labels.append(gt_obj.long().cpu())
            if all_feature_spaces:
                # A single raw GNN forward gives all spaces. Reconstruct the
                # exact unmasked MMG fusion, including its learned LayerNorm.
                node_groups = batch_ids[:, 0] if batch_ids.ndim > 1 else batch_ids
                edge_groups = node_groups[edge_input[0]] if edge_input.numel() else None
                fused_object = mmg.fuse_node(rel_out['object_pre'], global_obj, group_ids=node_groups)
                fused_edge = mmg.fuse_edge(rel_out['edge_pre'], rel_out['relation'], group_ids=edge_groups)
                object_fused.append(fused_object.float().cpu())
            if not raw_only and encoder_role == 'student':
                local_post = pre.student_object_local(global_obj)
                local_pre = pre.student_object_pre(rel_out['object_pre'])
                object_local_cosine.append(float(
                    (local_post * local_pre).sum(-1).mean().cpu()))
            if edge_input.numel() == 0:
                continue
            candidate_edges += len(gt_rel)
            positive_count = (gt_rel > 0).sum(-1)
            single = positive_count == 1
            multi = positive_count > 1
            direction_bits = gt_rel[:, direction_columns] > 0
            if axis_probe_enabled:
                projected_axes = direction_projector.project(rel_out['relation']) if dual_axis else None
                for axis, (valid, labels) in direction_axis_probe_groups(direction_bits).items():
                    if valid.any():
                        axis_features[axis].append(rel_out['relation'][valid].float().cpu())
                        axis_labels[axis].append(labels[valid].cpu())
                        if projected_axes is not None:
                            axis_projected_features[axis].append(projected_axes[axis][valid].float().cpu())
            semantic_valid = single & ~direction_bits.any(-1)
            direction_valid = direction_bits.sum(-1) == 1
            unlabeled_edges += int((positive_count == 0).sum())
            single_label_edges += int(single.sum())
            multi_label_edges += int(multi.sum())
            semantic_single_label_edges += int(semantic_valid.sum())
            directional_edges += int(direction_valid.sum())
            if single.any():
                relation = rel_out['relation'][single]
                if all_feature_spaces:
                    edge_pre.append(rel_out['edge_pre'][single].float().cpu())
                    edge_fused.append(fused_edge[single].float().cpu())
                edge_post.append(relation.float().cpu())
                edge_projected.append(
                    (relation if raw_only else modules['edge_invariant'](
                        pre.edge_invariant_input(relation))).float().cpu())
                edge_labels.append(gt_rel[single].argmax(-1).long().cpu())
            if semantic_valid.any():
                semantic_relation = rel_out['relation'][semantic_valid]
                semantic_edge_post.append(semantic_relation.float().cpu())
                semantic_edge_projected.append(
                    (semantic_relation if raw_only else modules['edge_invariant'](pre.edge_invariant_input(
                        semantic_relation))).float().cpu())
                semantic_edge_labels.append(
                    gt_rel[semantic_valid].argmax(-1).long().cpu())
            if direction_valid.any():
                direction_relation = rel_out['relation'][direction_valid]
                direction_post.append(direction_relation.float().cpu())
                direction_projected.append(
                    (direction_relation if raw_only else modules['edge_invariant'](pre.edge_invariant_input(
                        direction_relation))).float().cpu())
                direction_labels.append(
                    direction_bits[direction_valid].long().argmax(-1).cpu())
    finally:
        if disable_mmg_residual:
            mmg.residual_enabled = original_residual_enabled
        dataset.max_edges, dataset.preserve_positive_edges = \
            original_dataset_settings
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.random.set_rng_state(torch_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    if not object_post:
        return {'probe_status': 'no_objects'}
    if not post_only:
        object_pre = torch.cat(object_pre).numpy()
    object_post = torch.cat(object_post).numpy()
    object_projected = torch.cat(object_projected).numpy()
    object_labels = torch.cat(object_labels).numpy()
    pre_metrics = None if post_only else cluster(object_pre, object_labels, seed)
    result = {
        'probe_status': 'ok',
        'evaluation': 'unsupervised_clustering_gt_scoring',
        'encoder_role': encoder_role,
        'clustering_backend': clustering_backend,
        'feature_source': feature_source,
        'mmg_residual_applied': residual_applied,
        'mmg_context_alpha': training_context_alpha if residual_applied else None,
        'training_mmg_context_alpha': training_context_alpha,
        'training_edge_residual_enabled': getattr(mmg, 'edge_residual_enabled', True),
        'direction_learning_enabled': bool(pre.direction_weight > 0),
        'direction_target_mode': getattr(pre, 'direction_target_mode', 'dominant_axis'),
        'direction_raw_axis_dim': int(getattr(pre, 'direction_raw_axis_dim', 0)),
        'direction_classifier_mode': getattr(pre, 'direction_classifier_mode', 'cardinal'),
        'validation_scenes': int(scene_count),
        'full_validation_split': max_val_scenes <= 0,
        'max_edges_per_scene': int(max_edges),
        'candidate_edges': int(candidate_edges),
        'predicate_single_label_edges': int(single_label_edges),
        'predicate_semantic_single_label_edges': int(
            semantic_single_label_edges),
        'predicate_directional_edges': int(directional_edges),
        'direction_predicate_names': list(direction_names),
        'predicate_multi_label_edges_excluded': int(multi_label_edges),
        'predicate_unlabeled_edges_excluded': int(unlabeled_edges),
        'object_post_mmg': cluster(object_post, object_labels, seed),
        'object_projector': ({'status': 'disabled'} if raw_only else cluster(
            object_projected, object_labels, seed)),
        'shortcut_diagnostics': {
            'object_post_to_local_pre_cosine': float(np.mean(
                object_local_cosine)) if object_local_cosine else 0.0,
            'object_local_retention_higher_is_better': True,
        },
    }
    if post_only:
        result.update(post_only=True, evaluated_feature_spaces=['post'],
                      evaluation_scope=('training_included_3dssg_validation' if evaluation_in_training else 'held_out'),
                      pretraining_includes_evaluation_split=bool(evaluation_in_training))
    else:
        result['object_pre'] = pre_metrics
    if all_feature_spaces:
        result.update(all_feature_spaces=True,
                      evaluation_scope=('training_included_3dssg_validation' if evaluation_in_training else 'held_out'),
                      pretraining_includes_evaluation_split=bool(evaluation_in_training),
                      fusion_alpha={'object': float(mmg.node_context_scale()), 'edge': float(mmg.edge_context_scale())})
        result['object_pre']['representation'] = 'MMG_input_before_message_passing'
        result['object_fused_mmg'] = cluster(torch.cat(object_fused).numpy(), object_labels, seed)
        result['object_fused_mmg']['representation'] = 'LayerNorm(pre+learnable_alpha*raw_post)'
    if edge_post:
        edge_post = torch.cat(edge_post).numpy()
        edge_projected = torch.cat(edge_projected).numpy()
        edge_labels = torch.cat(edge_labels).numpy()
        result['edge_post_mmg'] = cluster(
            edge_post, edge_labels, seed)
        result['edge_invariant_projector'] = ({'status': 'disabled'} if raw_only else cluster(
            edge_projected, edge_labels, seed))
        if all_feature_spaces:
            for key, features, representation in (
                    ('edge_pre', edge_pre, 'projected_relation_MMG_input_before_message_passing'),
                    ('edge_fused_mmg', edge_fused, 'LayerNorm(pre+learnable_alpha*raw_post)' if mmg.edge_residual_enabled else 'raw_post')):
                result[key] = cluster(torch.cat(features).numpy(), edge_labels, seed)
                result[key]['representation'] = representation
    else:
        result['edge_post_mmg'] = {'status': 'no_single_label_edges'}
        result['edge_invariant_projector'] = {
            'status': 'no_single_label_edges'}
        if all_feature_spaces:
            result['edge_pre'] = {'status': 'no_single_label_edges'}
            result['edge_fused_mmg'] = {'status': 'no_single_label_edges'}
    if semantic_edge_post:
        semantic_edge_post = torch.cat(semantic_edge_post).numpy()
        semantic_edge_projected = torch.cat(
            semantic_edge_projected).numpy()
        semantic_edge_labels = torch.cat(semantic_edge_labels).numpy()
        result['edge_semantic_invariant_post_mmg'] = cluster(
            semantic_edge_post, semantic_edge_labels, seed)
        result['edge_semantic_invariant_projector'] = ({'status': 'disabled'} if raw_only else cluster(
            semantic_edge_projected, semantic_edge_labels, seed))
    else:
        result['edge_semantic_invariant_post_mmg'] = {
            'status': 'no_non_direction_single_label_edges'}
        result['edge_semantic_invariant_projector'] = {
            'status': 'no_non_direction_single_label_edges'}
    if direction_post:
        direction_post = torch.cat(direction_post).numpy()
        direction_projected = torch.cat(direction_projected).numpy()
        direction_labels = torch.cat(direction_labels).numpy()
        result['edge_directional_post_mmg'] = cluster(
            direction_post, direction_labels, seed)
        result['edge_directional_projector'] = ({'status': 'disabled'} if raw_only else cluster(
            direction_projected, direction_labels, seed))
    else:
        result['edge_directional_post_mmg'] = {
            'status': 'no_directional_edges'}
        result['edge_directional_projector'] = {
            'status': 'no_directional_edges'}
    if axis_probe_enabled:
        for axis in ('x', 'y'):
            result['edge_direction_axis_' + axis + '_post_mmg'] = (
                cluster(torch.cat(axis_features[axis]).numpy(),
                                torch.cat(axis_labels[axis]).numpy(), seed)
                if axis_features[axis] else {'status': 'no_axis_labels'})
            axis_dim = int(getattr(pre, 'direction_raw_axis_dim', 0))
            if axis_dim and axis_features[axis]:
                features = torch.cat(axis_features[axis]).numpy()
                start = (0 if axis == 'x' else axis_dim)
                result['edge_direction_axis_' + axis + '_raw_block'] = cluster(
                    features[:, start:start + axis_dim],
                    torch.cat(axis_labels[axis]).numpy(), seed)
                result['edge_direction_axis_' + axis + '_raw_block']['representation'] = (
                    'directly_supervised_raw_gnn_channels_%d_%d' % (start, start + axis_dim))
            if axis_projected_features[axis]:
                result['edge_direction_axis_'+axis+'_projector'] = cluster(
                    torch.cat(axis_projected_features[axis]).numpy(),
                    torch.cat(axis_labels[axis]).numpy(), seed)
                result['edge_direction_axis_'+axis+'_projector']['representation'] = (
                    'independent_full512_projector_' + str(pre.direction_axis_projector_dim))
    for key, value in result.items():
        if 'post_mmg' in key and isinstance(value, dict):
            value['representation'] = feature_source
    if spectral_probe:
        values = {key: torch.stack([row[key] for row in spectral_probe])
                  for key in spectral_probe[0]}
        averaged = {}
        for name in ('object', 'edge'):
            for stage in ('pre', 'post', 'target'):
                key = f'tssa_teacher_e_{stage}_{name}'
                averaged[key] = amsa.graph_mean(
                    values[key], values[f'tssa_teacher_valid_graphs_{name}'] > 0)
        averaged['tssa_teacher_pre_pairwise_cos_edge'] = amsa.graph_mean(
            values['tssa_teacher_pre_pairwise_cos_edge'],
            values['tssa_teacher_cosine_graphs_edge'] > 0)
        result['tssa_teacher_diagnostics'] = {
            key: float(value) for key, value in tssa.summarize_diagnostics(averaged).items()}
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        '--config',
        default='config/pretrain_joint_embedding_shortcut_v4.json')
    p.add_argument('--base-config', default=None,
                   help='optional model/dataset config override')
    p.add_argument('--exp', default=None)
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--batch-size', type=int, default=None)
    p.add_argument('--workers', type=int, default=None)
    p.add_argument('--accum-steps', type=int, default=None)
    p.add_argument('--max-scenes', type=int, default=-1)
    p.add_argument('--save-every', type=int, default=None)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--output', default=None)
    p.add_argument('--probe-every', type=int, default=None)
    p.add_argument('--probe-val-scenes', type=int, default=None)
    p.add_argument('--probe-max-edges', type=int, default=None)
    p.add_argument('--probe-patience', type=int, default=None)
    p.add_argument('--lr', type=float, default=None)
    p.add_argument('--eval-only', action='store_true')
    p.add_argument('--initial-weights', default=None,
                   help='warm-start from bundled active weights; optimizer/schedule start fresh')
    p.add_argument('--checkpoint', default=None,
                   help='pretrainer checkpoint used only with --eval-only')
    p.add_argument('--resume', default=None,
                   help='restore full training state and append existing probe history')
    p.add_argument('--allow-object-pre-scope-change', action='store_true',
                   help='explicitly continue with only object_pre_latent_scope changed all->masked')
    p.add_argument('--allow-dino-resume', action='store_true',
                   help='explicit visible-only DINO stage from a JEPA checkpoint')
    p.add_argument('--allow-barlow-resume', action='store_true',
                   help='explicit JEPA-to-JEPA+Barlow stage; restore all training state')
    p.add_argument('--require-cuda', action='store_true',
                   help='fail rather than starting CPU training when CUDA is unavailable')
    p.add_argument('--precision', choices=('fp32', 'bf16'), default=None,
                   help='autocast precision; parameters and optimizer remain FP32')
    p.add_argument('--benchmark-precision', action='store_true',
                   help='compare FP32/BF16 on identical cached real batches, then exit')
    p.add_argument('--profile-steps', type=int, default=0,
                   help='profile this many CUDA training batches then exit without checkpoints/probes')
    a = p.parse_args()
    if a.initial_weights and (a.resume or a.checkpoint):
        p.error('--initial-weights cannot combine with --resume/--checkpoint')
    if a.allow_dino_resume and (not a.resume or a.allow_barlow_resume or a.allow_object_pre_scope_change):
        p.error('--allow-dino-resume requires resume and cannot combine with other transitions')
    if a.allow_barlow_resume and not a.resume:
        p.error('--allow-barlow-resume requires --resume')
    if a.allow_barlow_resume and a.allow_object_pre_scope_change:
        p.error('Barlow resume cannot be combined with another objective change')
    if a.allow_object_pre_scope_change and not a.resume:
        p.error('--allow-object-pre-scope-change requires --resume')
    if a.resume and (a.eval_only or a.checkpoint or a.profile_steps > 0):
        p.error('--resume cannot be combined with evaluation or profiling')

    with open(a.config) as handle:
        pretrain_config = json.load(handle)
    base_config = a.base_config or pretrain_config.get('base_config', a.config)
    if not os.path.isabs(base_config):
        base_config = os.path.join(ROOT, base_config)
    train_cfg = pretrain_config.get('training', {})
    objective_cfg = pretrain_config.get('objectives', {})
    augmentation_cfg = pretrain_config.get('augmentation', {})
    edge_curriculum = train_cfg.get('dino_edge_curriculum')
    teacher_residual_schedule = train_cfg.get('teacher_mmg_residual_schedule')
    spectral_anchor_schedule = train_cfg.get('spectral_anchor_schedule')
    if edge_curriculum is not None:
        scheduled_dino_edge_hard_fraction(0, edge_curriculum)
        if (objective_cfg.get('cross_view_alignment', 'dino') != 'dino'
                or not objective_cfg.get('dino_visible_pairs_only', False)):
            raise ValueError('DINO edge curriculum requires DINO with common visible edge pairs')
    validate_objective_family(objective_cfg, augmentation_cfg)
    for key, default in {
        'exp': 'ctarm_mmg_disentangled_v2', 'epochs': 100,
        'batch_size': 8, 'workers': 0, 'accum_steps': 8,
        'save_every': 10, 'seed': 2020, 'output': 'output/pretrain',
        'probe_every': 1, 'probe_val_scenes': -1,
        'probe_max_edges': -1, 'probe_patience': 10, 'lr': 8e-4,
    }.items():
        if getattr(a, key) is None:
            setattr(a, key, train_cfg.get(key, default))
    if (a.require_cuda or a.profile_steps > 0) and not torch.cuda.is_available():
        raise RuntimeError('CUDA is required but no GPU is visible to this process')
    if a.profile_steps > 0:
        a.epochs, a.accum_steps, a.probe_every = 1, 1, 0
        a.max_scenes = a.profile_steps * a.batch_size
    scheduler_total_epochs = int(train_cfg.get('scheduler_total_epochs', a.epochs))
    if scheduler_total_epochs < a.epochs:
        raise ValueError('scheduler_total_epochs must be >= training epochs')
    if teacher_residual_schedule is not None:
        scheduled_teacher_mmg_residual_weight(0, scheduler_total_epochs, teacher_residual_schedule)
        if train_cfg.get('student_mmg_residual', True):
            raise ValueError('Teacher residual schedule requires student_mmg_residual=false')
    seed_all(a.seed)
    run_dir = os.path.join(a.output, a.exp)
    os.makedirs(run_dir, exist_ok=True)
    training_state_path = os.path.join(run_dir, 'training_state.jsonl')
    if not a.resume:
        with open(training_state_path, 'w'):
            pass
    os.environ.setdefault('MVIL_3RSCAN_ROOT','/home/hyc/hyc_work/sceneGraph/SGG_dataset/3RScan')
    c = Config(os.path.abspath(base_config))
    c.MODE = 'train'; c.EVAL = False
    c.DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'; c.exp = a.exp
    precision = validate_precision(a.precision or train_cfg.get('precision', 'fp32'), c.DEVICE)
    train_cfg['precision'] = precision
    clustering_backend = train_cfg.get('probe_clustering_backend', 'sklearn_cpu')
    if clustering_backend not in ('sklearn_cpu', 'torch_cuda'):
        raise ValueError('Unknown probe_clustering_backend')
    if clustering_backend == 'torch_cuda' and c.DEVICE != 'cuda':
        raise ValueError('torch_cuda clustering requires a CUDA device')
    c.PATH = os.path.join(run_dir, 'artifacts')
    c.MODEL_PATH = os.path.join(ROOT, 'src', 'model', 'SGFN_MMG', 'model.py')
    for key, value in pretrain_config.get('model_overrides', {}).items():
        c.MODEL[key] = value
    for key, value in pretrain_config.get('dataset_overrides', {}).items():
        c.dataset[key] = value
    if teacher_residual_schedule is not None and (
            not c.MODEL.get('MMG_RESIDUAL', False)
            or c.MODEL.get('MMG_RESIDUAL_MODE', 'learnable') != 'sum'
            or not c.MODEL.get('MMG_EDGE_RESIDUAL', True)):
        raise ValueError('Teacher residual schedule requires enabled sum-mode Object/Edge residuals')
    student_crops, student_view_points, teacher_view_points = resolve_view_specs(
        augmentation_cfg, c.dataset.num_points)
    object_backbone = str(c.MODEL.get('OBJECT_BACKBONE', '')).lower()
    if object_backbone not in ('pointmae', 'pointnet'):
        raise ValueError('Pre-training requires OBJECT_BACKBONE=pointmae or pointnet; got '
                         + repr(object_backbone))
    if (object_backbone == 'pointmae'
            and c.MODEL.get('POINT_MAE_LOAD_PRETRAINED', True)):
        pointmae_checkpoint = os.path.abspath(c.MODEL.POINT_MAE_CHECKPOINT)
        if not os.path.isfile(pointmae_checkpoint):
            raise FileNotFoundError('Point-MAE checkpoint not found: '
                                    + pointmae_checkpoint)
        append_jsonl(training_state_path, {'event': 'pointmae_checkpoint_verified',
            'path': pointmae_checkpoint})
    mask_strategy = augmentation_cfg.get('student_mask_strategy', 'contiguous_crop')
    # Both adapters implement the same PointNet-style input-space crop.
    # MAE subsequently groups patches strictly within the retained points.
    if mask_strategy == 'pointmae_patches':
        if object_backbone != 'pointmae':
            raise ValueError('Native MAE patches require OBJECT_BACKBONE=pointmae')
        if float(augmentation_cfg.get('student_point_drop', 0.)) != 0.:
            raise ValueError('Native patch masking must not also drop/resample points')
    if train_cfg.get('max_edges') is not None:
        c.dataset.max_edges = int(train_cfg['max_edges'])
    c.dataset.require_positive_relation = train_cfg.get(
        'require_positive_relation', False)
    c.dataset.preserve_positive_edges = train_cfg.get(
        'preserve_positive_edges', False)
    if train_cfg.get('compact_logging', False):
        initialization_path = os.path.join(a.output, a.exp, 'initialization.log')
        os.makedirs(os.path.dirname(initialization_path), exist_ok=True)
        with open(initialization_path, 'w') as initialization_log:
            with redirect_stdout(initialization_log):
                wrapper = MMGNet(c)
    else:
        wrapper = MMGNet(c)
    base = wrapper.model
    if train_cfg.get('object_gradient_checkpointing', False):
        if object_backbone != 'pointmae':
            raise ValueError('Object activation checkpointing requires MAE backbone')
        base.obj_encoder.encoder.blocks.gradient_checkpointing = True
        append_jsonl(training_state_path, {'event': 'activation_checkpointing',
            'enabled': True, 'preserve_rng': True, 'teacher_eval_unchanged': True})
    point_masker = (base.obj_encoder.group_and_mask
                    if mask_strategy == 'fps_groups' else None)
    if mask_strategy == 'fps_groups' and not callable(point_masker):
        raise ValueError('FPS input masking requires a group_and_mask adapter')
    if mask_strategy == 'pointmae_patches':
        group_count = base.obj_encoder.encoder.num_group
        group_size = base.obj_encoder.encoder.group_size
        visible_patch_counts = [group_count - int((1. - crop) * group_count)
                                for crop in student_crops]
        student_view_points = [count * group_size for count in visible_patch_counts]
    # Validation probes must see the complete candidate graph.
    wrapper.dataset_valid.max_edges = -1
    amsa_cfg = objective_cfg.get('amsa')
    tssa_cfg = objective_cfg.get('tssa')
    spectral_targets_enabled = amsa_cfg is not None or tssa_cfg is not None
    if spectral_targets_enabled and (teacher_residual_schedule is not None or
            augmentation_cfg.get('teacher_view_policy') != 'shared_global'):
        raise ValueError('Spectral targets require a complete shared teacher graph and no residual schedule')
    if tssa_cfg is not None and any(
            float(objective_cfg.get('loss_weights', {}).get(key, 0.)) != 0.
            for key in ('object', 'edge', 'triplet', 'prototype_balance')):
        raise ValueError('Set cross-view alignment and prototype loss weights to zero for TSSA')
    pre = CTARMiBOT(
        base.grounded_rel_head,
        amsa_rho=amsa_cfg['rho'] if amsa_cfg is not None else None,
        amsa_spectral_weight=amsa_cfg['spectral_weight'] if amsa_cfg is not None else 1.0,
        tssa_settings=tssa_cfg,
        object_encoder=base.obj_encoder,
        mmg=base.mmg,
        obj_mlp=base.mlp_3d,
        rel_proj=base.rel_feature_proj,
        semantic_dim=objective_cfg.get('semantic_dim', 128),
        proto_dim=objective_cfg.get('prototype_dim', 256),
        cross_view_alignment=objective_cfg.get('cross_view_alignment', 'dino'),
        barlow_redundancy_lambda=objective_cfg.get(
            'barlow_redundancy_lambda', 0.005),
        barlow_normalize_by_dim=objective_cfg.get(
            'barlow_normalize_by_dim', True),
        barlow_dim=objective_cfg.get('barlow_dim'),
        barlow_implementation=objective_cfg.get('barlow_implementation', 'population'),
        barlow_require_visible_endpoints=objective_cfg.get('barlow_require_visible_endpoints', False),
        jepa_diagnostics=objective_cfg.get('jepa_diagnostics', False),
        dino_visible_pairs_only=objective_cfg.get('dino_visible_pairs_only', False),
        dino_teacher_norm=objective_cfg.get('dino_teacher_norm', 'centering'),
        dino_sinkhorn_iters=objective_cfg.get('dino_sinkhorn_iters', 3),
        dino_edge_curriculum=edge_curriculum is not None,
        dino_edge_min_visible_endpoints=objective_cfg.get('dino_edge_min_visible_endpoints', 0),
        topology_masking_mode=objective_cfg.get('topology_masking_mode', 'edge_drop'),
        student_object_mask_ratios=objective_cfg.get('student_object_mask_ratios', (0.0, 0.5)),
        student_edge_mask_ratios=objective_cfg.get('student_edge_mask_ratios', (0.5, 0.0)),
        min_visible_context_nodes=objective_cfg.get('min_visible_context_nodes', 1),
        min_visible_context_neighbors=objective_cfg.get('min_visible_context_neighbors', 0),
        reliable_context_masking=objective_cfg.get('reliable_context_masking', False),
        object_jepa_scope=objective_cfg.get('object_jepa_scope', 'masked'),
        object_jepa_post_only=objective_cfg.get('object_jepa_post_only', False),
        object_jepa_masked_weight=objective_cfg.get('object_jepa_masked_weight', 1.0),
        object_jepa_visible_weight=objective_cfg.get('object_jepa_visible_weight', 1.0),
        object_pre_latent_weight=objective_cfg.get('object_pre_latent_weight', 0.0),
        object_pre_latent_scope=objective_cfg.get('object_pre_latent_scope', 'all'),
        edge_pre_latent_weight=objective_cfg.get('edge_pre_latent_weight', 0.0),
        object_raw_dino_weight=objective_cfg.get('object_raw_dino_weight', 0.0),
        edge_raw_dino_weight=objective_cfg.get('edge_raw_dino_weight', 0.0),
        student_mmg_residual=train_cfg.get('student_mmg_residual', True),
        direction_classifier_mode=objective_cfg.get('direction_classifier_mode', 'cardinal'),
        direction_supervise_masked_edges=objective_cfg.get('direction_supervise_masked_edges', False),
        direction_target_mode=objective_cfg.get('direction_target_mode', 'dominant_axis'),
        direction_bbox_margin_m=objective_cfg.get('direction_bbox_margin_m', 0.02),
        direction_bbox_relative_margin=objective_cfg.get('direction_bbox_relative_margin', 0.05),
        direction_confidence_scale=objective_cfg.get('direction_confidence_scale', 0.25),
        direction_raw_axis_dim=objective_cfg.get('direction_raw_axis_dim', 0),
        direction_axis_weight=objective_cfg.get('direction_axis_weight', 0.0),
        direction_axis_projector_dim=objective_cfg.get('direction_axis_projector_dim', 128),
        direction_axis_projector_hidden_dim=objective_cfg.get('direction_axis_projector_hidden_dim', 256),
        direction_order_margin=objective_cfg.get('direction_order_margin', .1),
        direction_order_noise_multiplier=objective_cfg.get('direction_order_noise_multiplier', 3.),
        teacher_momentum=objective_cfg.get('teacher_momentum_start', 0.996),
        variance_weight=objective_cfg.get('variance_weight', 1.0),
        covariance_weight=objective_cfg.get('covariance_weight', 0.04),
        raw_variance_weight=objective_cfg.get('raw_variance_weight', 10.0),
        raw_vcr_variance_weight=objective_cfg.get('raw_vcr_variance_weight', 0.0),
        raw_vcr_covariance_weight=objective_cfg.get('raw_vcr_covariance_weight', 0.0),
        intra_scene_energy_weight=objective_cfg.get('intra_scene_energy_weight', 0.0),
        intra_scene_energy_rho=objective_cfg.get('intra_scene_energy_rho', 0.85),
        raw_mean_anchor_weight=objective_cfg.get('raw_mean_anchor_weight', 0.0),
        object_pre_weight=objective_cfg.get('object_pre_weight', 0.5),
        object_raw_transport_weight=objective_cfg.get(
            'object_raw_transport_weight', 0.0),
        direction_weight=objective_cfg.get('direction_weight', 1.0),
        direction_margin=objective_cfg.get('direction_margin', 0.10),
        direction_vector_weight=objective_cfg.get(
            'direction_vector_weight', 1.0),
        direction_class_weight=objective_cfg.get(
            'direction_class_weight', 0.5),
        direction_equivariance_weight=objective_cfg.get(
            'direction_equivariance_weight', 0.05),
        edge_equivariant_dim=objective_cfg.get('edge_equivariant_dim', 0),
        edge_direct_invariant=objective_cfg.get(
            'edge_direct_invariant', False),
        edge_feature_equivariance_weight=objective_cfg.get(
            'edge_feature_equivariance_weight', 0.0),
        direction_class_temperature=objective_cfg.get(
            'direction_class_temperature', 0.1),
        structural_edge_drop_ratio=objective_cfg.get(
            'structural_edge_drop_ratio', 0.0),
        structural_topology_k=objective_cfg.get('structural_topology_k', 0),
        structural_topology_hops=objective_cfg.get(
            'structural_topology_hops', 1),
        structural_mask_mode=objective_cfg.get(
            'structural_mask_mode', 'local_random'),
        structural_target_blocks=objective_cfg.get(
            'structural_target_blocks', 1),
        masked_edge_latent_prediction=objective_cfg.get(
            'masked_edge_latent_prediction', False),
        masked_edge_geometry_mode=objective_cfg.get(
            'masked_edge_geometry_mode', 'full_19d'),
        paired_edge_masking=objective_cfg.get(
            'paired_edge_masking', False),
        factorization_weight=objective_cfg.get('factorization_weight', 0.0),
        prototype_balance_weight=objective_cfg.get(
            'prototype_balance_weight', 0.0),
        direction_source_relative_to_target=objective_cfg.get(
            'direction_source_relative_to_target', False),
        direction_axis_signs=objective_cfg.get(
            'direction_axis_signs', [1.0, 1.0]),
        object_contrast_weight=objective_cfg.get(
            'object_contrast_weight', 0.0),
        edge_contrast_weight=objective_cfg.get('edge_contrast_weight', 0.0),
        triplet_contrast_weight=objective_cfg.get(
            'triplet_contrast_weight', 0.0),
        contrast_temperature=objective_cfg.get('contrast_temperature', 0.2),
        endpoint_context_drop=objective_cfg.get(
            'endpoint_context_drop', 0.0),
        object_local_weight=objective_cfg.get('object_local_weight', 0.0),
        object_latent_weight=objective_cfg.get('object_latent_weight', 0.0),
        edge_latent_weight=objective_cfg.get('edge_latent_weight', 0.0),
        object_semantic_group_weight=objective_cfg.get(
            'object_semantic_group_weight', 0.0),
        object_semantic_group_max_entropy=objective_cfg.get(
            'object_semantic_group_max_entropy', 0.95),
        object_semantic_group_min_margin=objective_cfg.get(
            'object_semantic_group_min_margin', 0.0),
        object_semantic_group_min_keep=objective_cfg.get(
            'object_semantic_group_min_keep', 0.25),
        object_semantic_group_init_samples=objective_cfg.get(
            'object_semantic_group_init_samples', 2048),
        object_neighbor_weight=objective_cfg.get(
            'object_neighbor_weight', 0.0),
        object_neighbor_bank_size=objective_cfg.get(
            'object_neighbor_bank_size', 16384),
        object_neighbor_topk=objective_cfg.get(
            'object_neighbor_topk', 16),
        object_neighbor_min_bank=objective_cfg.get(
            'object_neighbor_min_bank', 2048),
        object_neighbor_teacher_temperature=objective_cfg.get(
            'object_neighbor_teacher_temperature', 0.05),
        object_neighbor_student_temperature=objective_cfg.get(
            'object_neighbor_student_temperature', 0.10),
        object_neighbor_max_entropy=objective_cfg.get(
            'object_neighbor_max_entropy', 0.95),
        object_neighbor_max_view_jsd=objective_cfg.get(
            'object_neighbor_max_view_jsd', 0.05),
        object_neighbor_bank_momentum=objective_cfg.get(
            'object_neighbor_bank_momentum', 0.90),
        object_neighbor_max_age=objective_cfg.get(
            'object_neighbor_max_age', 1000),
    ).to(c.DEVICE)

    if teacher_residual_schedule is not None:
        pre.set_teacher_mmg_residual_weight(scheduled_teacher_mmg_residual_weight(
            0, scheduler_total_epochs, teacher_residual_schedule))
        append_jsonl(training_state_path, {
            'event': 'teacher_mmg_residual_schedule', 'total_epochs': scheduler_total_epochs,
            **teacher_residual_schedule})
    if spectral_anchor_schedule is not None:
        n0, e0 = scheduled_spectral_anchor_angles(0, spectral_anchor_schedule)
        pre.student_mmg.set_spectral_anchor_angles(n0, e0)
        pre.teacher_mmg.set_spectral_anchor_angles(n0, e0)
        append_jsonl(training_state_path, {
            'event': 'spectral_anchor_schedule',
            'initial_node_theta': n0, 'initial_edge_theta': e0,
            **spectral_anchor_schedule})

    if a.initial_weights:
        from tools.weight_io import load_pretrain_weights
        weight_info = load_pretrain_weights(pre, a.initial_weights)
        append_jsonl(training_state_path, {'event': 'bundled_weights_warm_start', **weight_info})

    if a.checkpoint:
        if not a.eval_only:
            raise ValueError('--checkpoint is intentionally restricted to '
                             '--eval-only; use --resume to continue training')
        checkpoint = torch.load(a.checkpoint, map_location=c.DEVICE,
                                weights_only=False)
        if checkpoint.get('format') == 'TIP_JE3DSG_active_weights_v1':
            from tools.weight_io import load_pretrain_weights
            load_pretrain_weights(pre, checkpoint)
        else:
            state = checkpoint.get('pretrainer', checkpoint)
            pre.load_state_dict(state, strict=True)
        print('Evaluation checkpoint loaded:', os.path.abspath(a.checkpoint),
              flush=True)

    if a.eval_only:
        pre.eval()
        probe = relation_probe(
            pre, wrapper, max_val_scenes=a.probe_val_scenes,
            max_edges=a.probe_max_edges, seed=a.seed,
            encoder_role=train_cfg.get('probe_encoder_role', 'student'),
            raw_only=train_cfg.get('probe_raw_only', False),
            disable_mmg_residual=train_cfg.get('probe_disable_mmg_residual', False),
            clustering_backend=train_cfg.get('probe_clustering_backend', 'sklearn_cpu'),
            all_feature_spaces=train_cfg.get('probe_all_feature_spaces', False),
            post_only=train_cfg.get('probe_post_only', False),
            evaluation_in_training=pretrain_config.get('mixed_dataset', {}).get('include_3dssg_validation', False))
        if probe.get('all_feature_spaces') or probe.get('post_only'):
            probe['epoch'] = checkpoint.get('epoch', 0) if a.checkpoint else 0
            save_feature_space_probe(run_dir, probe)
        report = acceptance_report(
            probe, pretrain_config.get('acceptance_gates', {}))
        if report is not None:
            probe['acceptance'] = report
        probe['selection_score'] = semantic_probe_score(
            probe, train_cfg.get('selection_metrics', ('nmi', 'ari', 'acc')))
        print('online_cluster_probe', json.dumps(summarize_probe_metrics(probe), sort_keys=True),
              flush=True)
        return

    # Teachers were frozen by CTARMiBOT; select every student-side module.
    train_params = [parameter for parameter in pre.parameters()
                    if parameter.requires_grad]
    object_encoder_ids = {id(parameter) for parameter in pre.student_object.parameters()}
    mmg_ids = {id(parameter) for parameter in pre.student_mmg.parameters()}
    encoder_modules = (pre.student_head, pre.student_obj_mlp,
                       pre.student_rel_proj)
    encoder_ids = {id(parameter) for module in encoder_modules
                   if module is not None for parameter in module.parameters()}
    object_encoder_params = [parameter for parameter in train_params
                             if id(parameter) in object_encoder_ids]
    mmg_params = [parameter for parameter in train_params
                  if id(parameter) in mmg_ids]
    encoder_params = [parameter for parameter in train_params
                      if id(parameter) in encoder_ids]
    reserved_ids = object_encoder_ids | mmg_ids | encoder_ids
    proxy_params = [parameter for parameter in train_params
                    if id(parameter) not in reserved_ids]
    object_encoder_lr_scale = float(train_cfg.get(
        'object_encoder_lr_scale', train_cfg.get('pointmae_lr_scale', 0.1)
        if object_backbone == 'pointmae' else 1.0))
    mmg_lr_scale = float(train_cfg.get('mmg_lr_scale', 1.0))
    encoder_lr_scale = float(train_cfg.get('encoder_lr_scale', 1.0))
    parameter_groups = []
    for name, parameters, multiplier in (
            (object_backbone, object_encoder_params, object_encoder_lr_scale),
            ('mmg', mmg_params, mmg_lr_scale),
            ('feature_encoders', encoder_params, encoder_lr_scale),
            ('proxy_heads', proxy_params, 1.0)):
        if parameters:
            parameter_groups.append({
                'params': parameters, 'lr': a.lr * multiplier,
                'lr_multiplier': multiplier, 'group_name': name})
    opt = torch.optim.AdamW(
        parameter_groups, weight_decay=train_cfg.get('weight_decay', 1e-4),
        fused=(c.DEVICE == 'cuda'))
    partial_schedule = train_cfg.get('partial_order_schedule')
    gradient_budget = None
    if partial_schedule is not None:
        if pre.direction_target_mode != 'partial_order':
            raise ValueError('Partial-order schedule requires partial_order targets')
        partial_order_schedule(0, a.epochs, partial_schedule)
        gradient_budget = AuxiliaryGradientBudget(
            parameter_groups, pre.student_direction.parameters(),
            ratio=train_cfg.get('direction_gradient_ratio', .1))
    lr_warmup_epochs = int(train_cfg.get('lr_warmup_epochs', 0))
    learning_rate_scale(0, scheduler_total_epochs, lr_warmup_epochs)
    direction_schedule = train_cfg.get('direction_schedule')
    barlow_schedule = train_cfg.get('barlow_schedule')
    dino_schedule = train_cfg.get('dino_schedule')
    alignment_schedule = barlow_schedule if pre.cross_view_alignment == 'barlow_twins' else dino_schedule
    if dino_schedule is not None:
        if pre.cross_view_alignment != 'dino':
            raise ValueError('DINO schedule requires dino alignment')
        append_jsonl(training_state_path, {'event': 'dino_schedule', **dino_schedule})
    if barlow_schedule is not None:
        if pre.cross_view_alignment != 'barlow_twins':
            raise ValueError('Barlow schedule requires barlow_twins alignment')
        initial_weights = scheduled_barlow_weights(
            0, barlow_schedule, objective_cfg.get('loss_weights', {}))
        append_jsonl(training_state_path, {'event': 'barlow_schedule', **barlow_schedule,
            'initial_object_weight': initial_weights['object'],
            'initial_edge_weight': initial_weights['edge'],
            'disabled_heads_not_executed': True})
    direction_control_path = os.path.join(a.output, a.exp, 'direction_control.json')
    if direction_schedule is not None:
        if partial_schedule is not None or pre.direction_target_mode not in ('partial_order', 'bbox_multilabel'):
            raise ValueError('Delayed direction requires partial_order or bbox_multilabel without slow-EMA schedule')
        scheduled_direction_weight(0, direction_schedule)
        os.makedirs(os.path.dirname(direction_control_path), exist_ok=True)
        if not os.path.exists(direction_control_path):
            with open(direction_control_path, 'w') as handle:
                json.dump({'mode': 'auto'}, handle, indent=2)
        with open(direction_control_path) as handle:
            pre.direction_weight = scheduled_direction_weight(0, direction_schedule, json.load(handle))
        for parameter in pre.student_direction.parameters():
            parameter.requires_grad_(pre.direction_weight > 0)
    append_jsonl(training_state_path, {
        'event': 'training_setup', 'backbone': object_backbone,
        'base_lr': a.lr, 'object_encoder_lr': a.lr * object_encoder_lr_scale,
        'mmg_lr': a.lr * mmg_lr_scale, 'feature_encoder_lr': a.lr * encoder_lr_scale,
        'lr_warmup_epochs': lr_warmup_epochs, 'epochs': a.epochs,
        'scheduler_total_epochs': scheduler_total_epochs,
        'batch_size': a.batch_size, 'accum_steps': a.accum_steps,
        'precision': precision, 'master_parameter_dtype': 'float32',
        'loss_reduction_dtype': 'float32',
        'cross_view_alignment': pre.cross_view_alignment,
        'amsa': amsa_cfg,
        'tssa': tssa_cfg,
        'barlow_implementation': pre.barlow_implementation,
        'barlow_normalize_by_dim': pre.barlow_normalize_by_dim,
        'geometry_pose_mode': pre.student_head.geometry_pose_mode,
        'global_relation_geometry': getattr(pre.student_head, 'geometry_mode', 'anchor19'),
        'mmg_residual_mode': pre.student_mmg.residual_mode,
        'student_mmg_residual': pre.student_mmg.residual_enabled,
        'teacher_mmg_residual': pre.teacher_mmg.residual_enabled,
        'student_alpha_bounds': {'object': getattr(pre.student_mmg, 'node_residual_max', None),
                                 'edge': getattr(pre.student_mmg, 'edge_residual_max', None)},
        'teacher_mmg_residual_schedule': teacher_residual_schedule,
        'teacher_momentum_start': objective_cfg.get('teacher_momentum_start', 0.996),
        'object_jepa_scope': pre.object_jepa_scope,
        'edge_pre_latent_weight': pre.edge_pre_latent_weight,
        'direction_target_mode': pre.direction_target_mode,
        'direction_weight': pre.direction_weight,
        'topology_masking_mode': pre.topology_masking_mode,
        'student_object_mask_ratios': pre.student_object_mask_ratios,
        'student_edge_mask_ratios': pre.student_edge_mask_ratios,
        'student_local_crop_ratios': student_crops,
        'student_mask_strategy': mask_strategy,
        'student_view_points': student_view_points,
        'teacher_view_points': teacher_view_points,
        'probe_encoder_role': train_cfg.get('probe_encoder_role', 'student'),
        'probe_disable_mmg_residual': train_cfg.get('probe_disable_mmg_residual', False),
        'object_jepa_post_only': pre.object_jepa_post_only,
        'edge_raw_dino_weight': pre.edge_raw_dino_weight,
        'probe_all_feature_spaces': train_cfg.get('probe_all_feature_spaces', False),
        'probe_post_only': train_cfg.get('probe_post_only', False),
        'dino_edge_min_visible_endpoints': pre.dino_edge_min_visible_endpoints,
        'probe_clustering_backend': train_cfg.get('probe_clustering_backend', 'sklearn_cpu'),
        'shared_topology': augmentation_cfg.get('shared_topology', {}).get('enabled', False),
        'resume': bool(a.resume), 'optimizer': 'AdamW',
        'dino_edge_curriculum': edge_curriculum,
        **mmg_residual_snapshot(pre.student_mmg, 'student'),
        **mmg_residual_snapshot(pre.teacher_mmg, 'teacher'),
    })
    append_jsonl(training_state_path, {'event': 'checkpoint_policy',
        'save_every_epochs': a.save_every,
        'latest_every_epoch': bool(train_cfg.get('keep_latest', False)),
        'best_probe': True, 'atomic_replace': True})
    training_dataset, mixed_info = mixed_pretrain_dataset(
        wrapper.dataset_train, pretrain_config.get('mixed_dataset'),
        c.dataset.num_points, len(wrapper.dataset_valid.relationNames),
        ssg_validation=wrapper.dataset_valid)
    if mixed_info is not None:
        append_jsonl(training_state_path, {'event': 'mixed_pretrain_dataset', **mixed_info})
        os.makedirs(os.path.join(a.output, a.exp), exist_ok=True)
        with open(os.path.join(a.output, a.exp, 'mixed_dataset.json'), 'w') as handle:
            json.dump(mixed_info, handle, indent=2)
    loader = DataLoader(training_dataset, batch_size=a.batch_size,
                        shuffle=True, num_workers=a.workers, drop_last=False,
                        collate_fn=collate_fn_mmg,
                        pin_memory=(c.DEVICE == 'cuda'),
                        persistent_workers=(a.workers > 0))
    start_epoch = 0; iteration = 0; best_probe = -float('inf'); stale_probe = 0
    probe_path = os.path.join(a.output, a.exp, 'online_cluster_probe.jsonl')
    os.makedirs(os.path.dirname(probe_path), exist_ok=True)
    diagnostic_path = os.path.join(a.output, a.exp, 'jepa_diagnostics.jsonl')
    detail_metrics_path = os.path.join(a.output, a.exp, 'train_metrics_detail.jsonl')
    if a.resume:
        checkpoint = torch.load(a.resume, map_location='cpu', weights_only=False)
        previous_clustering_backend = checkpoint['pretrain_config'].get(
            'training', {}).get('probe_clustering_backend', 'sklearn_cpu')
        previous_precision = checkpoint['pretrain_config'].get('training', {}).get('precision', 'fp32')
        if previous_precision != precision:
            append_jsonl(training_state_path, {
                'event': 'precision_transition', 'previous': previous_precision,
                'current': precision, 'master_parameters': 'float32'})
        start_epoch, iteration, rng_restored = resume_training(
            checkpoint, pre, opt, pretrain_config, a.epochs, a.seed,
            allow_object_pre_scope_change=a.allow_object_pre_scope_change,
            allow_barlow_resume=a.allow_barlow_resume,
            allow_dino_resume=a.allow_dino_resume)
        if a.allow_dino_resume:
            append_jsonl(training_state_path, {'event': 'jepa_to_visible_dino_transition',
                'source_epoch': start_epoch, 'effective_from_epoch': start_epoch + 1,
                'dino_object_final_weight': .1, 'dino_edge_final_weight': .1,
                'ramp_epochs': 5, 'common_visible_pairs_only': True,
                'center_from_selected_teacher_targets_only': True,
                'jepa_and_augmentation_unchanged': True,
                'optimizer_ema_rng_restored': rng_restored})
        if a.allow_barlow_resume:
            append_jsonl(training_state_path, {
                'event': 'jepa_to_jepa_barlow_transition',
                'source_checkpoint': os.path.abspath(a.resume),
                'completed_epochs': start_epoch, 'effective_from_epoch': start_epoch + 1,
                'object_barlow_weight': objective_cfg['loss_weights']['object'],
                'edge_barlow_weight': objective_cfg['loss_weights']['edge'],
                'jepa_and_regularizer_weights_preserved': True,
                'full_model_optimizer_ema_rng_restored': rng_restored})
        if a.allow_object_pre_scope_change:
            append_jsonl(training_state_path, {'event': 'objective_scope_transition', **dict(
                name='object_pre_latent_scope',
                previous=checkpoint.get('pretrain_config', {}).get('objectives', {}).get(
                    'object_pre_latent_scope', 'all'), current=pre.object_pre_latent_scope,
                effective_from_epoch=start_epoch + 1, loss_weight=pre.object_pre_latent_weight,
                full_training_state_restored=True)})
        del checkpoint
        if a.probe_every > 0:
            best_probe, stale_probe = resume_probe_history(probe_path, start_epoch, train_cfg)
            if not os.path.isfile(os.path.join(a.output, a.exp, 'best_cluster_probe.pt')):
                raise FileNotFoundError('Resume requires the previous best_cluster_probe.pt')
            if previous_clustering_backend != clustering_backend:
                prior_best = os.path.join(run_dir,
                    'best_cluster_probe_' + previous_clustering_backend + '_before_transition.pt')
                if not os.path.exists(prior_best):
                    os.link(os.path.join(run_dir,'best_cluster_probe.pt'),prior_best)
                append_jsonl(training_state_path, {
                    'event': 'probe_backend_transition',
                    'previous': previous_clustering_backend,'current': clustering_backend,
                    'effective_from_epoch': start_epoch+1,
                    'previous_best_preserved': prior_best,
                    'selection_history_filtered_by_backend': True})
        append_jsonl(training_state_path, {'event': 'training_resumed', **dict(
            checkpoint=os.path.abspath(a.resume), completed_epochs=start_epoch,
            next_epoch=start_epoch + 1, total_epochs=a.epochs, update=iteration,
            optimizer_restored=True, ema_teacher_restored=True,
            rng_restored=rng_restored, best_probe_score=best_probe,
            history_preserved=True)})
        if not rng_restored:
            append_jsonl(training_state_path, {'event': 'legacy_checkpoint_rng_missing',
                'fallback': 'seed + completed_epochs', 'model_ema_optimizer_restored': True})
    else:
        # A fresh run must not append metrics from an incompatible/older run.
        with open(probe_path, 'w'):
            pass
        with open(detail_metrics_path, 'w'):
            pass
        if pre.jepa_diagnostics:
            with open(diagnostic_path, 'w'):
                pass
        if train_cfg.get('probe_all_feature_spaces', False) or train_cfg.get('probe_post_only', False):
            with open(os.path.join(run_dir, 'online_feature_spaces.jsonl'), 'w'):
                pass
    teacher_temp_start = objective_cfg.get('teacher_temperature_start', 0.07)
    teacher_temp_end = objective_cfg.get('teacher_temperature_end', 0.04)
    teacher_temp_warmup = objective_cfg.get('teacher_temperature_warmup_epochs', 10)
    momentum_start = objective_cfg.get('teacher_momentum_start', 0.996)
    student_drop = augmentation_cfg.get('student_point_drop', 0.15)
    student_jitter = augmentation_cfg.get('student_jitter_std', 0.01)
    teacher_drop = augmentation_cfg.get('teacher_point_drop', 0.0)
    teacher_jitter = augmentation_cfg.get('teacher_jitter_std', 0.0)
    teacher_local_crop = augmentation_cfg.get(
        'teacher_local_crop_ratio', 1.0)
    teacher_view_policy = augmentation_cfg.get('teacher_view_policy', 'per_view')
    scale_min, scale_max = augmentation_cfg.get('scene_scale', [1.0, 1.0])
    rotation_min, rotation_max = augmentation_cfg.get(
        'rotation_degrees', [-180.0, 180.0])
    rotation_min = math.radians(rotation_min)
    rotation_max = math.radians(rotation_max)
    loss_weights = objective_cfg.get('loss_weights', {})
    restore_crop_coordinates = bool(augmentation_cfg.get('restore_crop_world_coordinates', False))
    shared_topology = augmentation_cfg.get('shared_topology', {})
    object_neighbor_warmup_epochs = int(objective_cfg.get(
        'object_neighbor_warmup_epochs', 0))

    if not a.resume and train_cfg.get('probe_before_training', True) and a.probe_every > 0:
        pre.eval()
        probe = relation_probe(
            pre, wrapper, max_val_scenes=a.probe_val_scenes,
            max_edges=a.probe_max_edges, seed=a.seed,
            encoder_role=train_cfg.get('probe_encoder_role', 'student'),
            raw_only=train_cfg.get('probe_raw_only', False),
            disable_mmg_residual=train_cfg.get('probe_disable_mmg_residual', False),
            clustering_backend=train_cfg.get('probe_clustering_backend', 'sklearn_cpu'),
            all_feature_spaces=train_cfg.get('probe_all_feature_spaces', False),
            post_only=train_cfg.get('probe_post_only', False),
            evaluation_in_training=pretrain_config.get('mixed_dataset', {}).get('include_3dssg_validation', False))
        probe['epoch'] = 0
        report = acceptance_report(
            probe, pretrain_config.get('acceptance_gates', {}))
        if report is not None:
            probe['acceptance'] = report
        probe['selection_score'] = semantic_probe_score(
            probe, train_cfg.get('selection_metrics', ('nmi', 'ari', 'acc')))
        with open(probe_path, 'a') as f:
            f.write(json.dumps(probe) + '\n')
        if 'tssa_teacher_diagnostics' in probe:
            append_jsonl(diagnostic_path, {'event': 'online_cluster_probe', 'epoch': 0,
                                          **probe['tssa_teacher_diagnostics']})
        save_feature_space_probe(run_dir, probe)
        print('online_cluster_probe', json.dumps(summarize_probe_metrics(probe), sort_keys=True),
              flush=True)
        best_probe = probe['selection_score']
        save_state(os.path.join(a.output, a.exp, 'best_cluster_probe.pt'), pre,
                   opt, 0, 0, pretrain_config)

    if a.benchmark_precision:
        from src.pretrain.precision_benchmark import benchmark_precision
        benchmark_precision(pre, opt, loader, wrapper, pretrain_config, start_epoch,
                            run_dir, a.accum_steps, point_masker)
        return
    if a.profile_steps > 0:
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch, a.epochs):
      pre.train(); pre._freeze_teacher(); count = 0; micro_count = 0
      if teacher_residual_schedule is not None:
        teacher_context_weight = scheduled_teacher_mmg_residual_weight(
            epoch, scheduler_total_epochs, teacher_residual_schedule)
        pre.set_teacher_mmg_residual_weight(teacher_context_weight)
        append_jsonl(training_state_path, {
            'event': 'teacher_mmg_residual_weight', 'epoch': epoch + 1,
            'weight': teacher_context_weight})
      if spectral_anchor_schedule is not None:
        node_theta, edge_theta = scheduled_spectral_anchor_angles(
            epoch, spectral_anchor_schedule)
        pre.student_mmg.set_spectral_anchor_angles(node_theta, edge_theta)
        pre.teacher_mmg.set_spectral_anchor_angles(node_theta, edge_theta)
        append_jsonl(training_state_path, {
            'event': 'spectral_anchor_angles', 'epoch': epoch + 1,
            'node_theta': node_theta, 'edge_theta': edge_theta})
      if edge_curriculum is not None:
        fraction = scheduled_dino_edge_hard_fraction(epoch, edge_curriculum)
        pre.set_dino_edge_hard_fraction(fraction)
        append_jsonl(training_state_path, {
            'event': 'dino_edge_curriculum', 'epoch': epoch + 1,
            'hard_fraction': fraction, **edge_curriculum})
      data_source_scenes = {}
      progress = epoch / max(scheduler_total_epochs - 1, 1)
      lr_scale = learning_rate_scale(epoch, scheduler_total_epochs, lr_warmup_epochs)
      for group in opt.param_groups:
          group['lr'] = (a.lr * group.get('lr_multiplier', 1.0)
                         * lr_scale)
      temp_progress = (1.0 if teacher_temp_warmup <= 0 else
                       min((epoch + 1) / teacher_temp_warmup, 1.0))
      pre.set_teacher_temperature(teacher_temp_start + temp_progress
                                  * (teacher_temp_end - teacher_temp_start))
      teacher_momentum = 1.0 - (1.0 - momentum_start) \
          * (math.cos(math.pi * progress) + 1.0) * 0.5
      epoch_loss_weights = scheduled_barlow_weights(
          epoch, alignment_schedule, loss_weights)
      if partial_schedule is not None:
          stage = partial_order_schedule(epoch, scheduler_total_epochs, partial_schedule)
          teacher_momentum = stage['teacher_momentum']
          epoch_loss_weights['direction'] = stage['direction_weight']
          append_jsonl(training_state_path, {'event': 'pretrain_stage', 'epoch': epoch + 1,
              **stage, 'direction_gradient_ratio': gradient_budget.ratio})
      if direction_schedule is not None:
          with open(direction_control_path) as handle:
              direction_control = json.load(handle)
          epoch_loss_weights['direction'] = scheduled_direction_weight(
              epoch, direction_schedule, direction_control)
          pre.direction_weight = epoch_loss_weights['direction']
          for parameter in pre.student_direction.parameters():
              parameter.requires_grad_(pre.direction_weight > 0)
          append_jsonl(training_state_path, {'event': 'pretrain_stage', 'epoch': epoch + 1,
              'direction_weight': pre.direction_weight,
              'direction_control': direction_control.get('mode', 'auto'),
              'direction_start_epoch': direction_schedule.get('start_epoch', 101),
              'barlow_start_epoch': (barlow_schedule or {}).get('start_epoch'),
              'dino_start_epoch': (dino_schedule or {}).get('start_epoch'),
              'barlow_object_weight': epoch_loss_weights.get('object', 1.) if pre.cross_view_alignment == 'barlow_twins' else 0.,
              'dino_object_weight': epoch_loss_weights.get('object', 1.) if pre.cross_view_alignment == 'dino' else 0.,
              'barlow_edge_weight': epoch_loss_weights.get('edge', 1.) if pre.cross_view_alignment == 'barlow_twins' else 0.,
              'dino_edge_weight': epoch_loss_weights.get('edge', 1.) if pre.cross_view_alignment == 'dino' else 0.,
              'teacher_momentum': teacher_momentum})
      if pre.student_object is not None:
        # The object encoder must receive the new direct alignment objective
        # from epoch one; freezing it reproduced the poor object probe.
        for parameter in pre.student_object.parameters():
            parameter.requires_grad_(True)
      accum_logs=[]; accum_edge=[]; accum_object=[]; accum_triplet=[]
      accum_object_semantic=[]
      opt.zero_grad(set_to_none=True)
      for items in loader:
        if a.max_scenes>0 and count>=a.max_scenes: break
        obj,_,_,edges,desc,batch,scan=wrapper.data_processing_val(items)
        if obj.shape[0] == 0: continue
        for scene_id in scan:
            domain = str(scene_id).split('::', 1)[0] if '::' in str(scene_id) else '3dssg'
            data_source_scenes[domain] = data_source_scenes.get(domain, 0) + 1
        if pre.object_neighbor_weight > 0:
            scene_keys, object_uids = object_identity_keys(scan, batch)
        else:
            scene_keys = object_uids = None
        original_nodes, original_edges = len(obj), len(edges)
        if shared_topology.get('enabled', False):
            kept, _, augmented_edges = shared_topology_indices(
                edges.T.contiguous().long(), batch,
                probability=float(shared_topology.get('probability', .5)),
                node_drop_range=shared_topology.get('node_drop_range', (.1, .2)),
                edge_drop_range=shared_topology.get('edge_drop_range', (.1, .3)),
                min_nodes=int(shared_topology.get('min_nodes', 6)),
                min_degree=int(shared_topology.get('min_degree', 2)))
            obj, desc, batch = obj[kept], desc[kept], batch[kept]
            if scene_keys is not None:
                scene_keys, object_uids = scene_keys[kept], object_uids[kept]
            edges = augmented_edges.T.contiguous()
        scene_ids = batch[:, 0].long().unique(sorted=True)
        num_scenes = len(scene_ids)
        angles1 = torch.empty(num_scenes, device=c.DEVICE).uniform_(
            rotation_min, rotation_max)
        angles2 = torch.empty(num_scenes, device=c.DEVICE).uniform_(
            rotation_min, rotation_max)
        scales = torch.empty(num_scenes, device=c.DEVICE).uniform_(scale_min, scale_max)
        # Student and teacher observe the same known scene transforms. Only
        # the student gets strong stochastic corruption.
        patch1 = patch2 = teacher_patch1 = teacher_patch2 = None
        shared_canonical = (
            mask_strategy == 'pointmae_patches'
            and rotation_min == 0.0 and rotation_max == 0.0
            and scale_min == 1.0 and scale_max == 1.0
            and student_jitter == 0.0
            and teacher_drop == 0.0 and teacher_jitter == 0.0
            and teacher_local_crop == 1.0
            and teacher_view_policy == 'shared_global'
            and (teacher_view_points is None or int(teacher_view_points) == int(obj.shape[-1]))
        )
        if shared_canonical:
            tv1, td1, to1 = make_batched_view(
                obj, desc, batch, angles1,
                point_drop=0.0, jitter_std=0.0, scene_scales=scales,
                local_crop_ratio=1.0, output_num_points=obj.shape[-1],
                return_point_offsets=True)
            tv2, td2, to2 = tv1, td1, to1
            with torch.no_grad():
                shared_groups = pre.student_object.encoder.group_divider(
                    tv1[:, :3].transpose(1, 2).contiguous(), return_indices=True)
            v1, d1, o1, patch1 = make_pointmae_batched_view(
                pre.student_object, obj, desc, batch, angles1, scales,
                mask_ratio=1. - student_crops[0], jitter_std=0.0,
                mask_type=augmentation_cfg.get('pointmae_mask_type', 'rand'),
                precomputed_full=(tv1, td1, to1), precomputed_groups=shared_groups)
            v2, d2, o2, patch2 = make_pointmae_batched_view(
                pre.student_object, obj, desc, batch, angles2, scales,
                mask_ratio=1. - student_crops[1], jitter_std=0.0,
                mask_type=augmentation_cfg.get('pointmae_mask_type', 'rand'),
                precomputed_full=(tv1, td1, to1), precomputed_groups=shared_groups)
            teacher_patch1 = {'precomputed_group': (shared_groups[0], shared_groups[1])}
            teacher_patch2 = teacher_patch1
        else:
            if mask_strategy == 'pointmae_patches':
                v1,d1,o1,patch1 = make_pointmae_batched_view(
                    pre.student_object, obj, desc, batch, angles1, scales,
                    mask_ratio=1.-student_crops[0], jitter_std=student_jitter,
                    mask_type=augmentation_cfg.get('pointmae_mask_type', 'rand'))
                v2,d2,o2,patch2 = make_pointmae_batched_view(
                    pre.student_object, obj, desc, batch, angles2, scales,
                    mask_ratio=1.-student_crops[1], jitter_std=student_jitter,
                    mask_type=augmentation_cfg.get('pointmae_mask_type', 'rand'))
            else:
              v1,d1,o1 = make_batched_view(obj, desc, batch, angles1,
                                      point_drop=student_drop,
                                      jitter_std=student_jitter,
                                      scene_scales=scales,
                                      local_crop_ratio=student_crops[0],
                                      point_masker=point_masker,
                                      output_num_points=student_view_points[0],
                                      return_point_offsets=True)
              v2,d2,o2 = make_batched_view(obj, desc, batch, angles2,
                                      point_drop=student_drop,
                                      jitter_std=student_jitter,
                                      scene_scales=scales,
                                      local_crop_ratio=student_crops[1],
                                      point_masker=point_masker,
                                      output_num_points=student_view_points[1],
                                      return_point_offsets=True)
            tv1,td1,to1 = make_batched_view(obj, desc, batch, angles1,
                                        point_drop=teacher_drop,
                                        jitter_std=teacher_jitter,
                                        scene_scales=scales,
                                        local_crop_ratio=teacher_local_crop,
                                        output_num_points=teacher_view_points,
                                        return_point_offsets=True)
            if teacher_view_policy == 'shared_global':
                tv2, td2, to2 = tv1, td1, to1
            else:
                tv2,td2,to2 = make_batched_view(obj, desc, batch, angles2,
                                            point_drop=teacher_drop,
                                            jitter_std=teacher_jitter,
                                            scene_scales=scales,
                                            local_crop_ratio=teacher_local_crop,
                                            output_num_points=teacher_view_points,
                                            return_point_offsets=True)
        e=edges.t().contiguous().long()
        edge_scene = batch[e[0], 0].long()
        edge_angles1, edge_angles2 = angles1[edge_scene], angles2[edge_scene]
        with training_autocast(precision):
            loss,logs=pre.loss_views(
                v1, v2, edge_angles1, edge_angles2, e, d1, d2, batch,
                teacher_view1=tv1, teacher_view2=tv2,
                teacher_descriptor1=td1, teacher_descriptor2=td2,
                object_scene_keys=scene_keys, object_uids=object_uids,
                student_point_offsets1=o1 if restore_crop_coordinates else None,
                student_point_offsets2=o2 if restore_crop_coordinates else None,
                teacher_point_offsets1=to1 if restore_crop_coordinates else None,
                teacher_point_offsets2=to2 if restore_crop_coordinates else None,
                student_patch_view1=patch1, student_patch_view2=patch2,
                teacher_patch_view1=teacher_patch1, teacher_patch_view2=teacher_patch2,
                object_neighbor_enabled=(epoch >= object_neighbor_warmup_epochs),
                weights=epoch_loss_weights)
        if teacher_residual_schedule is not None:
            logs['teacher_mmg_residual_weight'] = loss.new_tensor(teacher_context_weight)
        logs['topology_shared_node_keep_fraction'] = loss.new_tensor(len(obj) / max(original_nodes, 1))
        logs['topology_shared_edge_keep_fraction'] = loss.new_tensor(len(edges) / max(original_edges, 1))
        if gradient_budget is not None:
            auxiliary = logs.pop('_direction_objective')
            reference = logs.pop('_jepa_objective')
            gradient_budget.backward(loss, auxiliary, reference, divisor=float(a.accum_steps),
                active=epoch_loss_weights['direction'] > 0)
            del auxiliary, reference
        else:
            # Private graph tensors are only needed by the optional gradient
            # budget. Do not retain their autograd graphs in logged metrics.
            logs.pop('_direction_objective', None)
            logs.pop('_jepa_objective', None)
            (loss / float(a.accum_steps)).backward()
        del loss
        with torch.no_grad():
            accum_edge.append(logs.pop('_center_edge'))
            accum_object.append(logs.pop('_center_object'))
            accum_triplet.append(logs.pop('_center_triplet'))
            accum_object_semantic.append(
                logs.pop('_center_object_semantic'))
        accum_logs.append(logs); micro_count += 1; count+=len(scene_ids)
        if micro_count >= a.accum_steps:
            budget_diagnostic = gradient_budget.apply() if gradient_budget is not None else {}
            torch.nn.utils.clip_grad_norm_(train_params, 5.0, error_if_nonfinite=spectral_targets_enabled); opt.step()
            pre.update_teacher(teacher_momentum)
            with torch.no_grad():
                pre.update_center(
                    torch.cat(accum_edge), torch.cat(accum_object),
                    torch.cat(accum_triplet),
                    torch.cat(accum_object_semantic))
            logs={k: torch.stack([x[k] for x in accum_logs]).mean() for k in accum_logs[0]}
            iteration+=1; micro_count=0; accum_logs=[]; accum_edge=[]; accum_object=[]; accum_triplet=[]; accum_object_semantic=[]
            should_log = iteration == 1 or iteration % max(1, int(train_cfg.get('log_every', 20))) == 0
            gradient_diagnostic = dict(budget_diagnostic)
            if should_log and pre.jepa_diagnostics and pre.topology_masking_mode == 'complementary_tokens':
                for name, module in (
                        ('object_encoder', pre.student_object),
                        ('relation_encoder', pre.student_head),
                        ('relation_projection', pre.student_rel_proj),
                        ('gnn', pre.student_mmg),
                        ('object_predictor', pre.student_object_predictor),
                        ('object_pre_predictor', pre.student_object_pre_predictor),
                        ('direction_classifier', pre.student_direction_classifier),
                        ('direction_head', pre.student_direction),
                        ('edge_predictor', pre.student_edge_predictor),
                        ('edge_pre_predictor', pre.student_edge_pre_predictor)):
                    if module is None:
                        continue
                    norms = [p.grad.detach().float().norm().square()
                             for p in module.parameters() if p.grad is not None]
                    gradient_diagnostic[f'grad_{name}_l2'] = (
                        float(torch.stack(norms).sum().sqrt()) if norms else 0.0)
                for name in ('object_mask_token', 'edge_mask_token'):
                    gradient = getattr(pre, name).grad
                    gradient_diagnostic[f'grad_{name}_l2'] = (
                        float(gradient.detach().norm()) if gradient is not None else 0.0)
            opt.zero_grad(set_to_none=True)
            if should_log:
                train_log = summarize_training_metrics(logs, objective_cfg, epoch_loss_weights)
                console_log = summarize_console_train_metrics(logs, objective_cfg, epoch_loss_weights)
                append_jsonl(detail_metrics_path, {
                    'epoch': epoch + 1, 'update': iteration, **train_log})
                append_jsonl(training_state_path, {
                    'event': 'training_update', 'epoch': epoch + 1, 'update': iteration,
                    'base_lr': a.lr * lr_scale, 'teacher_momentum': teacher_momentum,
                    'direction_weight': pre.direction_weight,
                    'barlow_object_weight': epoch_loss_weights.get('object', 0.0) if pre.cross_view_alignment == 'barlow_twins' else 0.,
                    'dino_object_weight': epoch_loss_weights.get('object', 0.0) if pre.cross_view_alignment == 'dino' else 0.,
                    'dino_object_raw_weight': epoch_loss_weights.get('object_raw_dino', 0.0) if pre.cross_view_alignment == 'dino' else 0.,
                    'barlow_edge_weight': epoch_loss_weights.get('edge', 0.0) if pre.cross_view_alignment == 'barlow_twins' else 0.,
                    'dino_edge_weight': epoch_loss_weights.get('edge', 0.0) if pre.cross_view_alignment == 'dino' else 0.,
                    'dino_edge_raw_weight': epoch_loss_weights.get('edge_raw_dino', 0.0) if pre.cross_view_alignment == 'dino' else 0.,
                    **({key: float(logs[key]) for key in (
                        'dino_edge_curriculum_hard_fraction', 'dino_edge_easy_pairs',
                        'dino_edge_hard_selected_pairs', 'dino_edge_selected_pairs')}
                       if edge_curriculum is not None else {}),
                    **mmg_residual_snapshot(pre.student_mmg, 'student'),
                    **mmg_residual_snapshot(pre.teacher_mmg, 'teacher'),
                })
                if pre.jepa_diagnostics:
                    # Keep the requested console display limited to active
                    # losses; collapse/shortcut checks live in a separate file.
                    diagnostic = {key: float(value) for key, value in logs.items()
                                  if key.startswith(('jepa_object_view', 'jepa_object_all_view',
                                      'jepa_object_visible_view', 'jepa_object_pre_view',
                                      'jepa_relation_view', 'topology_', 'object_jepa_',
                                      'relation_health_', 'amsa_', 'tssa_', 'teacher_e_',
                                      'pre_edge_pairwise_cos', 'riemannian_',
                                      'intra_scene_energy_', 'raw_vcr_', 'raw_mean_anchor'))
                                  or (pre.cross_view_alignment == 'dino' and key.startswith(
                                      ('dino_', 'edge_prototype_', 'object_prototype_')))}
                    if pre.direction_weight > 0:
                        diagnostic.update({key: float(logs[key]) for key in (
                            'direction_class_samples', 'direction_vector_samples',
                            'direction_class_coverage', 'direction_accuracy', 'direction_angle_deg')})
                        if pre.direction_target_mode in ('bbox_multilabel', 'partial_order'):
                            diagnostic.update({key: float(logs[key]) for key in (
                                'direction_axis_accuracy', 'direction_axis_coverage',
                                'direction_multilabel_fraction')})
                    diagnostic.update(epoch=epoch + 1, update=iteration)
                    diagnostic.update(gradient_diagnostic)
                    with open(diagnostic_path, 'a') as handle:
                        handle.write(json.dumps(diagnostic, sort_keys=True) + '\n')
                print('train_metrics', json.dumps(console_log, sort_keys=True),
                      flush=True)
      if micro_count > 0:
        scale = float(a.accum_steps) / float(micro_count)
        for parameter in pre.parameters():
            if parameter.grad is not None: parameter.grad.mul_(scale)
        if gradient_budget is not None:
            budget_diagnostic = gradient_budget.apply(rescale=scale)
            if pre.jepa_diagnostics:
                with open(diagnostic_path, 'a') as handle:
                    handle.write(json.dumps(dict(epoch=epoch+1, update=iteration+1,
                        partial_accumulation=True, **budget_diagnostic), sort_keys=True)+'\n')
        torch.nn.utils.clip_grad_norm_(train_params, 5.0, error_if_nonfinite=spectral_targets_enabled); opt.step()
        pre.update_teacher(teacher_momentum)
        with torch.no_grad():
            pre.update_center(
                torch.cat(accum_edge), torch.cat(accum_object),
                torch.cat(accum_triplet), torch.cat(accum_object_semantic))
        iteration+=1
        opt.zero_grad(set_to_none=True)
      if a.profile_steps > 0:
        torch.cuda.synchronize()
        # A full save has aliased module readouts plus pretrainer/Adam state;
        # count unique storages to estimate the real per-epoch disk footprint.
        storages = {}
        def checkpoint_bytes(value):
            if torch.is_tensor(value):
                storage = value.untyped_storage()
                storages[(str(value.device), storage.data_ptr())] = storage.nbytes()
            elif isinstance(value, dict):
                for item in value.values(): checkpoint_bytes(item)
            elif isinstance(value, (tuple, list)):
                for item in value: checkpoint_bytes(item)
        checkpoint_bytes(pre.state_dict()); checkpoint_bytes(opt.state_dict())
        print('cuda_memory_profile', json.dumps({
            'data_source_scenes': data_source_scenes,
            'batch_size': a.batch_size, 'steps': iteration, 'scenes': count,
            'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
            'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
            'estimated_full_checkpoint_gib': sum(storages.values()) / 2**30,
        }), flush=True)
        return
      if (epoch+1)%a.save_every==0 or epoch==a.epochs-1:
        if not train_cfg.get('keep_latest', False):
          save_state(os.path.join(a.output,a.exp,'epoch_%03d.pt'%(epoch+1)),
                     pre,opt,epoch+1,iteration,pretrain_config)
      stop_after_probe = False
      if a.probe_every > 0 and (epoch + 1) % a.probe_every == 0:
        was_training = pre.training
        pre.eval()
        probe = relation_probe(
            pre, wrapper, max_val_scenes=a.probe_val_scenes,
            max_edges=a.probe_max_edges, seed=a.seed,
            encoder_role=train_cfg.get('probe_encoder_role', 'student'),
            raw_only=train_cfg.get('probe_raw_only', False),
            disable_mmg_residual=train_cfg.get('probe_disable_mmg_residual', False),
            clustering_backend=train_cfg.get('probe_clustering_backend', 'sklearn_cpu'),
            all_feature_spaces=train_cfg.get('probe_all_feature_spaces', False),
            post_only=train_cfg.get('probe_post_only', False),
            evaluation_in_training=pretrain_config.get('mixed_dataset', {}).get('include_3dssg_validation', False))
        probe['epoch'] = epoch + 1
        report = acceptance_report(
            probe, pretrain_config.get('acceptance_gates', {}))
        if report is not None:
            probe['acceptance'] = report
        probe['selection_score'] = semantic_probe_score(
            probe, train_cfg.get('selection_metrics', ('nmi', 'ari', 'acc')))
        with open(probe_path, 'a') as f:
            f.write(json.dumps(probe) + '\n')
        if 'tssa_teacher_diagnostics' in probe:
            append_jsonl(diagnostic_path, {'event': 'online_cluster_probe', 'epoch': epoch + 1,
                                          **probe['tssa_teacher_diagnostics']})
        save_feature_space_probe(run_dir, probe)
        print('online_cluster_probe', json.dumps(summarize_probe_metrics(probe), sort_keys=True),
              flush=True)
        # Select the transferable representation with configured clustering
        # metrics; projector diagnostics stay in the JSONL file.
        score = probe['selection_score']
        if score > best_probe + 1e-5:
            best_probe, stale_probe = score, 0
            save_state(os.path.join(a.output, a.exp, 'best_cluster_probe.pt'), pre,
                       opt, epoch+1, iteration, pretrain_config)
        else:
            stale_probe += 1
        if was_training:
            pre.train(); pre._freeze_teacher()
        if a.probe_patience > 0 and stale_probe >= a.probe_patience:
            append_jsonl(training_state_path, {'event': 'early_stop',
                'reason': 'online probe has not improved', 'stale_checks': stale_probe})
            stop_after_probe = True
      if train_cfg.get('keep_latest', False):
        save_epoch_checkpoints(os.path.join(a.output,a.exp), pre, opt,
                               epoch+1, iteration, pretrain_config, a.epochs,
                               a.save_every, keep_latest=True)
      append_jsonl(training_state_path, {'event': 'epoch_complete', 'epoch': epoch + 1,
          'scenes': count, 'data_source_scenes': data_source_scenes,
          'teacher_momentum': teacher_momentum,
          **mmg_residual_snapshot(pre.student_mmg, 'student'),
          **mmg_residual_snapshot(pre.teacher_mmg, 'teacher')})
      if stop_after_probe:
        break


if __name__=='__main__': main()
