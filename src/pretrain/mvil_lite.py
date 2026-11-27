"""Single-modality MVIL-Lite objectives for 3D scene graph pre-training.

The transferable encoder is unchanged: ObjectEncoder -> Grounded Relation
Field -> MMG.  Three pre-training-only projectors apply Barlow Twins to the
post-MMG object, edge and directed-triplet streams.  A late DEC phase refines
the triplet space without labels or cross-modal supervision.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def off_diagonal(matrix):
    rows, columns = matrix.shape
    if rows != columns:
        raise ValueError("off_diagonal expects a square matrix")
    return matrix.flatten()[:-1].view(rows - 1, rows + 1)[:, 1:].flatten()


class BarlowProjector(nn.Module):
    """Projector used by the released MVIL implementation."""

    def __init__(self, in_dim, hidden_dim=1024, out_dim=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
            nn.BatchNorm1d(out_dim),
        )

    def forward(self, features):
        return self.net(features)


class DECProjector(nn.Module):
    def __init__(self, in_dim, hidden_dim=512, out_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, features):
        return self.net(features)


class NormalizeIdentity(nn.Module):
    def forward(self, features):
        return F.normalize(features, dim=-1)


class NormalizeScale(nn.Module):
    """Normalize DEC inputs while preserving useful Student-t distances."""

    def __init__(self, scale=1.0):
        super().__init__()
        self.scale = float(scale)

    def forward(self, features):
        return F.normalize(features, dim=-1) * self.scale


def barlow_twins_loss(view_a, view_b, redundancy_lambda=5e-3,
                      eps=1e-4):
    """MVIL's redundancy-reduction loss with stable population statistics."""
    if view_a.shape != view_b.shape:
        raise ValueError("Barlow views must have identical shapes")
    if view_a.shape[0] < 2:
        zero = (view_a.sum() + view_b.sum()) * 0.0
        return zero, zero.detach(), zero.detach()
    a = (view_a - view_a.mean(0)) / view_a.std(
        0, unbiased=False).clamp_min(eps)
    b = (view_b - view_b.mean(0)) / view_b.std(
        0, unbiased=False).clamp_min(eps)
    correlation = a.T @ b / view_a.shape[0]
    on_diag = (torch.diagonal(correlation) - 1.0).square().sum()
    off_diag = off_diagonal(correlation).square().sum()
    return on_diag + redundancy_lambda * off_diag, on_diag, off_diag


def barlow_twins_chunk_gradients(view_a_chunks, view_b_chunks,
                                  redundancy_lambda=5e-3):
    """Compute one Barlow objective over several micro-batches.

    The chunks are detached deliberately.  Gradients with respect to the
    concatenated projector outputs are returned per chunk and can be replayed
    through the encoder with vector-Jacobian products.  This makes gradient
    accumulation enlarge the *correlation-statistics batch* as well as the
    optimizer batch, without retaining every encoder activation graph.
    """
    if len(view_a_chunks) != len(view_b_chunks) or not view_a_chunks:
        raise ValueError("Barlow chunk lists must be non-empty and aligned")
    sizes = [len(chunk) for chunk in view_a_chunks]
    if sizes != [len(chunk) for chunk in view_b_chunks]:
        raise ValueError("Paired Barlow chunks must have matching lengths")
    view_a = torch.cat([chunk.detach() for chunk in view_a_chunks]) \
        .requires_grad_(True)
    view_b = torch.cat([chunk.detach() for chunk in view_b_chunks]) \
        .requires_grad_(True)
    loss, diagonal, off_diagonal_term = barlow_twins_loss(
        view_a, view_b, redundancy_lambda)
    gradient_a, gradient_b = torch.autograd.grad(loss, (view_a, view_b))
    return {
        "loss": loss.detach(),
        "on_diag": diagonal.detach(),
        "off_diag": off_diagonal_term.detach(),
        "grad_a": list(gradient_a.detach().split(sizes)),
        "grad_b": list(gradient_b.detach().split(sizes)),
        "samples": int(sum(sizes)),
    }


def dec_soft_assignment(features, centers, alpha=1.0):
    distance = (features[:, None, :] - centers[None, :, :]).square().sum(-1)
    assignment = (1.0 + distance / alpha).pow(-(alpha + 1.0) / 2.0)
    return assignment / assignment.sum(-1, keepdim=True).clamp_min(1e-12)


def dec_target_distribution(assignments):
    frequency = assignments.sum(0, keepdim=True).clamp_min(1e-12)
    target = assignments.square() / frequency
    return target / target.sum(-1, keepdim=True).clamp_min(1e-12)


def dec_kl_loss(assignments, targets):
    return F.kl_div(assignments.clamp_min(1e-12).log(), targets.detach(),
                    reduction="batchmean")


class MVILLite(nn.Module):
    """Barlow Twins + late DEC around the existing single-modality MMG."""

    def __init__(self, relation_head, object_encoder, mmg, obj_mlp, rel_proj,
                 projector_hidden=1024, projector_dim=2048,
                 dec_hidden=512, dec_dim=64, num_clusters=20,
                 redundancy_lambda=5e-3):
        super().__init__()
        self.student_head = relation_head
        self.student_object = object_encoder
        self.student_mmg = mmg
        self.student_obj_mlp = obj_mlp
        self.student_rel_proj = rel_proj
        self.redundancy_lambda = float(redundancy_lambda)

        self.student_object_post = BarlowProjector(
            512, projector_hidden, projector_dim)
        self.student_edge_invariant = BarlowProjector(
            512, projector_hidden, projector_dim)
        self.student_triplet = BarlowProjector(
            1536, projector_hidden, projector_dim)
        self.triplet_dec = DECProjector(1536, dec_hidden, dec_dim)
        self.cluster_centers = nn.Parameter(torch.empty(num_clusters, dec_dim))
        nn.init.xavier_uniform_(self.cluster_centers)
        self.register_buffer("dec_initialized", torch.zeros((), dtype=torch.bool))

        # Compatibility hooks for the existing label-free online probe.  They
        # do not create additional objectives or trainable branches.
        self.student_object_pre = NormalizeIdentity()
        self.student_object_local = NormalizeIdentity()

    def edge_invariant_input(self, relation):
        return relation

    def encode(self, head, obj_points, edges, descriptor, batch_ids,
               mmg, obj_mlp, rel_proj, object_encoder, **unused):
        relation = head(obj_points, edges, descriptor,
                        endpoint_context_drop=0.0)
        object_backbone = object_encoder(obj_points)
        object_pre = obj_mlp(object_backbone)
        if object_pre.shape[-1] == 504:
            spatial = descriptor[:, 3:].clone()
            spatial[:, 6:] = spatial[:, 6:].clamp_min(1e-6).log()
            object_pre = torch.cat((object_pre, spatial), dim=-1)
        if object_pre.shape[-1] != 512:
            raise RuntimeError(
                f"MMG expects a 512-D object input, got {object_pre.shape[-1]}")
        edge_pre = rel_proj(relation["relation"])
        object_post, edge_post = mmg(
            object_pre, edge_pre, edges, batch_ids,
            descriptor[:, :3].clone(), descriptor.clone(), istrain=False)
        encoded = {
            "relation": edge_post,
            "pre_relation": relation,
            "edge_pre": edge_pre,
            "object_pre": object_pre,
            "object_backbone": object_backbone,
        }
        return encoded, relation["anchor_feature"], object_post

    @staticmethod
    def triplets(object_features, edge_features, edges):
        source, target = edges[0].long(), edges[1].long()
        return torch.cat((object_features[source], edge_features,
                          object_features[target]), dim=-1)

    def representation(self, points, edges, descriptor, batch_ids):
        encoded, _, objects = self.encode(
            self.student_head, points, edges, descriptor, batch_ids,
            self.student_mmg, self.student_obj_mlp, self.student_rel_proj,
            self.student_object)
        triplets = self.triplets(objects, encoded["relation"], edges)
        return encoded, objects, encoded["relation"], triplets

    def loss_views(self, view_a, view_b, edges, descriptor_a,
                   descriptor_b, batch_ids, weights=None,
                   dec_targets=None, dec_valid=None):
        weights = weights or {}
        encoded_a, objects_a, edges_a, triplets_a = self.representation(
            view_a, edges, descriptor_a, batch_ids)
        encoded_b, objects_b, edges_b, triplets_b = self.representation(
            view_b, edges, descriptor_b, batch_ids)

        projected = {
            "object_a": self.student_object_post(objects_a),
            "object_b": self.student_object_post(objects_b),
            "edge_a": self.student_edge_invariant(edges_a),
            "edge_b": self.student_edge_invariant(edges_b),
            "triplet_a": self.student_triplet(triplets_a),
            "triplet_b": self.student_triplet(triplets_b),
        }
        losses = {}
        diagnostics = {}
        for name in ("object", "edge", "triplet"):
            loss, diagonal, off_diagonal_term = barlow_twins_loss(
                projected[name + "_a"], projected[name + "_b"],
                self.redundancy_lambda)
            losses[name] = loss
            diagnostics[name + "_on_diag"] = diagonal
            diagnostics[name + "_off_diag"] = off_diagonal_term

        total = (float(weights.get("object", 1.0)) * losses["object"]
                 + float(weights.get("edge", 1.0)) * losses["edge"]
                 + float(weights.get("triplet", 1.0)) * losses["triplet"])
        dec_loss = total.new_zeros(())
        dec_a = self.triplet_dec(triplets_a)
        dec_b = self.triplet_dec(triplets_b)
        if dec_targets is not None and dec_targets.numel():
            if dec_valid is not None:
                dec_a, dec_b = dec_a[dec_valid], dec_b[dec_valid]
            q_a = dec_soft_assignment(dec_a, self.cluster_centers)
            q_b = dec_soft_assignment(dec_b, self.cluster_centers)
            dec_loss = 0.5 * (dec_kl_loss(q_a, dec_targets)
                              + dec_kl_loss(q_b, dec_targets))
            total = total + float(weights.get("dec", 5.0)) * dec_loss

        logs = {
            "loss": total.detach(),
            "barlow_object": losses["object"].detach(),
            "barlow_edge": losses["edge"].detach(),
            "barlow_triplet": losses["triplet"].detach(),
            "dec": dec_loss.detach(),
            **{key: value.detach() for key, value in diagnostics.items()},
            "raw_object_variance": torch.cat((objects_a, objects_b)).var(
                0, unbiased=False).mean().detach(),
            "raw_edge_variance": torch.cat((edges_a, edges_b)).var(
                0, unbiased=False).mean().detach(),
            "dec_feature_variance": torch.cat((dec_a, dec_b)).var(
                0, unbiased=False).mean().detach(),
        }
        return total, logs


class LocalGlobalBarlowDEC(nn.Module):
    """Two local graph views aligned to one canonical global view.

    This variant intentionally has no triplet projector, triplet Barlow loss,
    or triplet DEC head.  DEC acts directly on the transferable post-MMG
    object and edge representations.
    """

    def __init__(self, relation_head, object_encoder, mmg, obj_mlp, rel_proj,
                 projector_hidden=512, projector_dim=256,
                 dec_hidden=256, dec_dim=64, object_clusters=160,
                 edge_clusters=32, redundancy_lambda=5e-3,
                 structural_edge_drop_ratio=0.20,
                 structural_topology_k=256, topology_hops=1,
                 paired_edge_masking=True, endpoint_context_drop=0.75,
                 dec_frequency_momentum=0.99,
                 dec_target_mode="online_ema_frequency",
                 dec_feature_scale=1.0,
                 object_dec_init_samples=8192,
                 edge_dec_init_samples=32768):
        super().__init__()
        self.student_head = relation_head
        self.student_object = object_encoder
        self.student_mmg = mmg
        self.student_obj_mlp = obj_mlp
        self.student_rel_proj = rel_proj
        self.redundancy_lambda = float(redundancy_lambda)
        self.structural_edge_drop_ratio = float(structural_edge_drop_ratio)
        self.structural_topology_k = int(structural_topology_k)
        self.topology_hops = int(topology_hops)
        self.paired_edge_masking = bool(paired_edge_masking)
        self.endpoint_context_drop = float(endpoint_context_drop)
        self.dec_frequency_momentum = float(dec_frequency_momentum)
        self.dec_target_mode = str(dec_target_mode)
        self.object_dec_init_samples = int(object_dec_init_samples)
        self.edge_dec_init_samples = int(edge_dec_init_samples)

        self.student_object_post = BarlowProjector(
            512, projector_hidden, projector_dim)
        self.student_edge_invariant = BarlowProjector(
            512, projector_hidden, projector_dim)
        # DEC works on the normalized transferable embeddings themselves,
        # rather than hiding clustering quality inside another learned head.
        self.object_dec = NormalizeScale(dec_feature_scale)
        self.edge_dec = NormalizeScale(dec_feature_scale)
        self.object_cluster_centers = nn.Parameter(torch.empty(
            object_clusters, 512))
        self.edge_cluster_centers = nn.Parameter(torch.empty(
            edge_clusters, 512))
        nn.init.xavier_uniform_(self.object_cluster_centers)
        nn.init.xavier_uniform_(self.edge_cluster_centers)
        self.register_buffer("object_dec_initialized",
                             torch.zeros((), dtype=torch.bool))
        self.register_buffer("edge_dec_initialized",
                             torch.zeros((), dtype=torch.bool))
        self.register_buffer(
            "object_cluster_frequency",
            torch.full((object_clusters,), 1.0 / object_clusters))
        self.register_buffer(
            "edge_cluster_frequency",
            torch.full((edge_clusters,), 1.0 / edge_clusters))
        # Bounded CPU queues are populated during the epoch immediately before
        # DEC starts. They are intentionally not checkpoint state.
        self._object_dec_init_chunks = []
        self._edge_dec_init_chunks = []
        self._object_dec_init_count = 0
        self._edge_dec_init_count = 0

        # Names consumed by the common online probe.
        self.student_object_pre = NormalizeIdentity()
        self.student_object_local = NormalizeIdentity()

    def edge_invariant_input(self, relation):
        return relation

    def encode(self, head, obj_points, edges, descriptor, batch_ids,
               mmg, obj_mlp, rel_proj, object_encoder,
               edge_token_mask=None, endpoint_context_drop=0.0, **unused):
        relation = head(
            obj_points, edges, descriptor,
            endpoint_context_drop=float(endpoint_context_drop))
        object_backbone = object_encoder(obj_points)
        object_pre = obj_mlp(object_backbone)
        if object_pre.shape[-1] == 504:
            spatial = descriptor[:, 3:].clone()
            spatial[:, 6:] = spatial[:, 6:].clamp_min(1e-6).log()
            object_pre = torch.cat((object_pre, spatial), dim=-1)
        if object_pre.shape[-1] != 512:
            raise RuntimeError(
                f"MMG expects a 512-D object input, got {object_pre.shape[-1]}")
        edge_pre = rel_proj(relation["relation"])
        mmg_kwargs = {}
        if edge_token_mask is not None:
            mmg_kwargs = {
                "edge_active_mask": ~edge_token_mask,
                "topology_hops": self.topology_hops,
            }
        object_post, edge_post = mmg(
            object_pre, edge_pre, edges, batch_ids,
            descriptor[:, :3].clone(), descriptor.clone(), istrain=False,
            **mmg_kwargs)
        encoded = {
            "relation": edge_post,
            "pre_relation": relation,
            "edge_pre": edge_pre,
            "object_pre": object_pre,
            "object_backbone": object_backbone,
        }
        return encoded, relation["anchor_feature"], object_post

    def representation(self, points, edges, descriptor, batch_ids,
                       edge_token_mask=None, endpoint_context_drop=0.0):
        encoded, _, objects = self.encode(
            self.student_head, points, edges, descriptor, batch_ids,
            self.student_mmg, self.student_obj_mlp, self.student_rel_proj,
            self.student_object, edge_token_mask=edge_token_mask,
            endpoint_context_drop=endpoint_context_drop)
        return encoded, objects, encoded["relation"]

    @staticmethod
    def _include_reverse_edges_and_keep_nodes(mask, edges, num_nodes):
        if mask is None or not mask.any() or edges.numel() == 0:
            return mask
        src, dst = edges[0].long(), edges[1].long()
        src_list = src.detach().cpu().tolist()
        dst_list = dst.detach().cpu().tolist()
        pair_to_indices = {}
        for index, (source, target) in enumerate(zip(src_list, dst_list)):
            pair_to_indices.setdefault((source, target), []).append(index)
        hidden = mask.clone()
        for index in torch.where(mask)[0].detach().cpu().tolist():
            for reverse in pair_to_indices.get(
                    (dst_list[index], src_list[index]), ()):
                hidden[reverse] = True
        active = ~hidden
        for node in range(int(num_nodes)):
            incident = torch.where((src == node) | (dst == node))[0]
            if incident.numel() == 0 or active[incident].any():
                continue
            restore = int(incident[0])
            hidden[restore] = False
            for reverse in pair_to_indices.get(
                    (dst_list[restore], src_list[restore]), ()):
                hidden[reverse] = False
            active = ~hidden
        return hidden

    def sample_edge_mask(self, descriptor, edges):
        """Hide a stochastic subset of local outgoing edges in one view."""
        if self.structural_edge_drop_ratio <= 0 or edges.numel() == 0:
            return None
        src, dst = edges[0].long(), edges[1].long()
        active = torch.zeros(len(src), dtype=torch.bool, device=edges.device)
        centers = descriptor[:, :3]
        for node in src.unique(sorted=True):
            incident = torch.where(src == node)[0]
            distance = torch.linalg.vector_norm(
                centers[dst[incident]] - centers[node], dim=-1)
            keep_count = min(max(self.structural_topology_k, 1), len(incident))
            nearest = incident[distance.topk(
                keep_count, largest=False).indices]
            keep = torch.rand(keep_count, device=edges.device) \
                >= self.structural_edge_drop_ratio
            keep[0] = True
            active[nearest[keep]] = True
        hidden = ~active
        if self.paired_edge_masking:
            hidden = self._include_reverse_edges_and_keep_nodes(
                hidden, edges, descriptor.shape[0])
        return hidden

    @staticmethod
    def _mean_barlow(local1, local2, global_features, mask1, mask2,
                     redundancy_lambda):
        values, diagonals, off_diagonals = [], [], []
        for local, mask in ((local1, mask1), (local2, mask2)):
            if mask is not None:
                valid = ~mask
                local, target = local[valid], global_features[valid]
            else:
                target = global_features
            value, diagonal, off_diagonal_term = barlow_twins_loss(
                local, target, redundancy_lambda)
            values.append(value); diagonals.append(diagonal)
            off_diagonals.append(off_diagonal_term)
        return (torch.stack(values).mean(), torch.stack(diagonals).mean(),
                torch.stack(off_diagonals).mean())

    def reset_online_dec_initialization(self):
        self._object_dec_init_chunks = []
        self._edge_dec_init_chunks = []
        self._object_dec_init_count = 0
        self._edge_dec_init_count = 0

    @staticmethod
    def _append_initialization_features(chunks, count, maximum, features):
        remaining = max(int(maximum) - int(count), 0)
        if remaining == 0:
            return count
        selected = features.detach()[:remaining].float().cpu()
        if selected.numel():
            chunks.append(selected)
            count += len(selected)
        return count

    @torch.no_grad()
    def collect_online_dec_initialization(self, object_features,
                                          edge_features):
        self._object_dec_init_count = self._append_initialization_features(
            self._object_dec_init_chunks, self._object_dec_init_count,
            self.object_dec_init_samples, object_features)
        self._edge_dec_init_count = self._append_initialization_features(
            self._edge_dec_init_chunks, self._edge_dec_init_count,
            self.edge_dec_init_samples, edge_features)

    def online_dec_initialization_features(self):
        if not self._object_dec_init_chunks or not self._edge_dec_init_chunks:
            raise RuntimeError("Online DEC initialization queue is empty")
        return (torch.cat(self._object_dec_init_chunks),
                torch.cat(self._edge_dec_init_chunks))

    def clear_online_dec_initialization(self):
        self.reset_online_dec_initialization()

    def _online_dec_loss(self, features, centers, running_frequency):
        assignments = dec_soft_assignment(features, centers)
        with torch.no_grad():
            batch_frequency = assignments.detach().mean(0)
            momentum = self.dec_frequency_momentum
            running_frequency.mul_(momentum).add_(
                batch_frequency, alpha=1.0 - momentum)
            running_frequency.div_(running_frequency.sum().clamp_min(1e-12))
            targets = assignments.detach().square() \
                / running_frequency[None].clamp_min(1e-12)
            targets = targets / targets.sum(-1, keepdim=True).clamp_min(1e-12)
            usage_entropy = -(batch_frequency * batch_frequency.clamp_min(
                1e-12).log()).sum() / math.log(len(batch_frequency))
        return dec_kl_loss(assignments, targets), usage_entropy

    def _global_target_dec_loss(self, global_features, local_features,
                                centers, running_frequency, masks):
        """Predict a stopped global DEC target from two local graph views.

        The global branch creates the sharpened target only.  Gradients reach
        the shared encoder and cluster centers exclusively through the two
        local predictions, preventing the same assignment from serving as
        both prediction and target in one optimization step.
        """
        with torch.no_grad():
            global_assignments = dec_soft_assignment(
                global_features.detach(), centers.detach())
            batch_frequency = global_assignments.mean(0)
            momentum = self.dec_frequency_momentum
            running_frequency.mul_(momentum).add_(
                batch_frequency, alpha=1.0 - momentum)
            running_frequency.div_(
                running_frequency.sum().clamp_min(1e-12))
            targets = global_assignments.square() \
                / running_frequency[None].clamp_min(1e-12)
            targets = targets / targets.sum(
                -1, keepdim=True).clamp_min(1e-12)
            cluster_count = global_assignments.shape[1]
            usage_entropy = -(batch_frequency * batch_frequency.clamp_min(
                1e-12).log()).sum() / math.log(cluster_count)
            sample_entropy = -(global_assignments * global_assignments.clamp_min(
                1e-12).log()).sum(-1).mean() / math.log(cluster_count)
            confidence = global_assignments.max(-1).values.mean()
            target_confidence = targets.max(-1).values.mean()
            hard_occupancy = global_assignments.argmax(-1).unique().numel() \
                / float(cluster_count)

        losses = []
        for local, mask in zip(local_features, masks):
            assignments = dec_soft_assignment(local, centers)
            local_targets = targets
            if mask is not None:
                valid = ~mask
                assignments = assignments[valid]
                local_targets = local_targets[valid]
            if assignments.numel():
                losses.append(dec_kl_loss(assignments, local_targets))
        if losses:
            loss = torch.stack(losses).mean()
        else:
            loss = global_features.sum() * 0.0
        diagnostics = {
            "usage_entropy": usage_entropy,
            "sample_entropy": sample_entropy,
            "confidence": confidence,
            "target_confidence": target_confidence,
            "hard_occupancy": global_features.new_tensor(hard_occupancy),
        }
        return loss, diagnostics

    def loss_views(self, local1, local2, global_view, edges,
                   descriptor1, descriptor2, global_descriptor, batch_ids,
                   weights=None, dec_active=False,
                   collect_dec_initialization=False):
        weights = weights or {}
        edge_mask1 = self.sample_edge_mask(descriptor1, edges)
        edge_mask2 = self.sample_edge_mask(descriptor2, edges)
        encoded1, objects1, edges1 = self.representation(
            local1, edges, descriptor1, batch_ids, edge_mask1,
            self.endpoint_context_drop)
        encoded2, objects2, edges2 = self.representation(
            local2, edges, descriptor2, batch_ids, edge_mask2,
            self.endpoint_context_drop)
        encoded_global, objects_global, edges_global = self.representation(
            global_view, edges, global_descriptor, batch_ids)

        object1 = self.student_object_post(objects1)
        object2 = self.student_object_post(objects2)
        object_global = self.student_object_post(objects_global)
        edge1 = self.student_edge_invariant(edges1)
        edge2 = self.student_edge_invariant(edges2)
        edge_global = self.student_edge_invariant(edges_global)
        object_loss, object_diag, object_off = self._mean_barlow(
            object1, object2, object_global, None, None,
            self.redundancy_lambda)
        edge_loss, edge_diag, edge_off = self._mean_barlow(
            edge1, edge2, edge_global, edge_mask1, edge_mask2,
            self.redundancy_lambda)
        total = (float(weights.get("object", 1.0)) * object_loss
                 + float(weights.get("edge", 1.0)) * edge_loss)

        object_dec_loss = total.new_zeros(())
        edge_dec_loss = total.new_zeros(())
        object_dec_entropy = total.new_zeros(())
        edge_dec_entropy = total.new_zeros(())
        object_dec_sample_entropy = total.new_zeros(())
        edge_dec_sample_entropy = total.new_zeros(())
        object_dec_confidence = total.new_zeros(())
        edge_dec_confidence = total.new_zeros(())
        object_dec_target_confidence = total.new_zeros(())
        edge_dec_target_confidence = total.new_zeros(())
        object_dec_hard_occupancy = total.new_zeros(())
        edge_dec_hard_occupancy = total.new_zeros(())
        object_dec_features = self.object_dec(objects_global)
        edge_dec_features = self.edge_dec(edges_global)
        if collect_dec_initialization:
            self.collect_online_dec_initialization(
                object_dec_features, edge_dec_features)
        if dec_active:
            if not (bool(self.object_dec_initialized)
                    and bool(self.edge_dec_initialized)):
                raise RuntimeError(
                    "Online DEC was activated before center initialization")
            if self.dec_target_mode == "global_stopgrad_cross_view":
                object_dec_loss, object_diagnostics = \
                    self._global_target_dec_loss(
                        object_dec_features,
                        (self.object_dec(objects1), self.object_dec(objects2)),
                        self.object_cluster_centers,
                        self.object_cluster_frequency, (None, None))
                edge_dec_loss, edge_diagnostics = \
                    self._global_target_dec_loss(
                        edge_dec_features,
                        (self.edge_dec(edges1), self.edge_dec(edges2)),
                        self.edge_cluster_centers,
                        self.edge_cluster_frequency, (edge_mask1, edge_mask2))
                object_dec_entropy = object_diagnostics["usage_entropy"]
                edge_dec_entropy = edge_diagnostics["usage_entropy"]
                object_dec_sample_entropy = object_diagnostics[
                    "sample_entropy"]
                edge_dec_sample_entropy = edge_diagnostics["sample_entropy"]
                object_dec_confidence = object_diagnostics["confidence"]
                edge_dec_confidence = edge_diagnostics["confidence"]
                object_dec_target_confidence = object_diagnostics[
                    "target_confidence"]
                edge_dec_target_confidence = edge_diagnostics[
                    "target_confidence"]
                object_dec_hard_occupancy = object_diagnostics[
                    "hard_occupancy"]
                edge_dec_hard_occupancy = edge_diagnostics["hard_occupancy"]
            elif self.dec_target_mode == "online_ema_frequency":
                object_dec_loss, object_dec_entropy = self._online_dec_loss(
                    object_dec_features, self.object_cluster_centers,
                    self.object_cluster_frequency)
                edge_dec_loss, edge_dec_entropy = self._online_dec_loss(
                    edge_dec_features, self.edge_cluster_centers,
                    self.edge_cluster_frequency)
            else:
                raise ValueError(
                    f"Unsupported DEC target mode: {self.dec_target_mode}")
            total = total + float(weights.get(
                "object_dec", 1.0)) * object_dec_loss
            total = total + float(weights.get(
                "edge_dec", 1.0)) * edge_dec_loss

        logs = {
            "loss": total.detach(),
            "barlow_object": object_loss.detach(),
            "barlow_edge": edge_loss.detach(),
            "object_on_diag": object_diag.detach(),
            "object_off_diag": object_off.detach(),
            "edge_on_diag": edge_diag.detach(),
            "edge_off_diag": edge_off.detach(),
            "dec_object": object_dec_loss.detach(),
            "dec_edge": edge_dec_loss.detach(),
            "dec_object_cluster_entropy": object_dec_entropy.detach(),
            "dec_edge_cluster_entropy": edge_dec_entropy.detach(),
            "dec_object_sample_entropy": object_dec_sample_entropy.detach(),
            "dec_edge_sample_entropy": edge_dec_sample_entropy.detach(),
            "dec_object_confidence": object_dec_confidence.detach(),
            "dec_edge_confidence": edge_dec_confidence.detach(),
            "dec_object_target_confidence":
                object_dec_target_confidence.detach(),
            "dec_edge_target_confidence": edge_dec_target_confidence.detach(),
            "dec_object_hard_occupancy": object_dec_hard_occupancy.detach(),
            "dec_edge_hard_occupancy": edge_dec_hard_occupancy.detach(),
            "dec_active": total.new_tensor(float(dec_active)).detach(),
            "raw_object_variance": torch.cat(
                (objects1, objects2, objects_global)).var(
                    0, unbiased=False).mean().detach(),
            "raw_edge_variance": torch.cat(
                (edges1, edges2, edges_global)).var(
                    0, unbiased=False).mean().detach(),
            "object_dec_feature_variance": object_dec_features.var(
                0, unbiased=False).mean().detach(),
            "edge_dec_feature_variance": edge_dec_features.var(
                0, unbiased=False).mean().detach(),
            "edge_visible_fraction_view1": (
                total.new_tensor(1.0) if edge_mask1 is None else
                (~edge_mask1).float().mean()).detach(),
            "edge_visible_fraction_view2": (
                total.new_tensor(1.0) if edge_mask2 is None else
                (~edge_mask2).float().mean()).detach(),
        }
        return total, logs
