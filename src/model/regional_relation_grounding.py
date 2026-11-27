"""Opt-in regional anchors; the legacy point-anchor head is left untouched.

A shared full-view FPS/KNN layout supplies positions. Student views independently
hide regional CONTENT before pair interaction and global pooling. Whole-object
masks additionally hide the complete regional layout, retaining only public pose.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from src.model.relation_grounding import GroundedRelationHead, farthest_point_sample


class RegionalAnchorEncoder(nn.Module):
    def __init__(self, in_dim=3, point_dim=128, num_anchors=48,
                 neighbors=32, mask_ratio=.5, metric_scale=1.):
        super().__init__()
        if in_dim != 3:
            raise ValueError('Regional anchors currently require XYZ-only input')
        if num_anchors < 2 or neighbors < 1 or not 0 <= mask_ratio < 1:
            raise ValueError('Invalid regional anchor settings')
        if not math.isfinite(metric_scale) or metric_scale <= 0:
            raise ValueError('Regional metric scale must be positive')
        self.num_anchors = int(num_anchors)
        self.neighbors = int(neighbors)
        self.mask_ratio = float(mask_ratio)
        self.metric_scale = float(metric_scale)
        self.point_mlp = nn.Sequential(
            nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, point_dim),
            nn.GELU(), nn.Linear(point_dim, point_dim))
        self.local_norm = nn.LayerNorm(point_dim)
        self.global_norm = nn.LayerNorm(point_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, point_dim))
        nn.init.normal_(self.mask_token, std=.02)
        self.position_proj = nn.Sequential(
            nn.Linear(3, point_dim), nn.GELU(), nn.Linear(point_dim, point_dim))
        self.visibility = nn.Embedding(2, point_dim)
        nn.init.normal_(self.visibility.weight, std=.02)

    @torch.no_grad()
    def prepare_regions(self, points, descriptor, point_offsets=None):
        """No teacher features: only shared centers, indices and raw regions."""
        with torch.autocast(device_type=points.device.type, enabled=False):
            xyz = points[:, :3].transpose(1, 2).float().contiguous()
            if xyz.shape[1] < self.num_anchors:
                raise ValueError('Full view has fewer points than regional anchors')
            indices = farthest_point_sample(xyz, self.num_anchors)
            centers = xyz.gather(1, indices[..., None].expand(-1, -1, 3))
            neighbor_indices = torch.cdist(centers, xyz).topk(
                min(self.neighbors, xyz.shape[1]), largest=False).indices
            batch = torch.arange(len(xyz), device=xyz.device)[:, None, None]
            neighborhoods = xyz[batch, neighbor_indices]
            public = descriptor[:, :3].float()
            offsets = (torch.zeros_like(public) if point_offsets is None
                       else point_offsets.float())
            world = centers + public[:, None] + offsets[:, None]
        return dict(centers=world, local_points=neighborhoods - centers[:, :, None],
                    anchor_indices=indices, neighbor_indices=neighbor_indices)

    def forward(self, layout, descriptor, object_token_mask=None,
                mask_regions=False, region_mask=None):
        centers = layout['centers']
        n, k, _ = centers.shape
        whole = (torch.zeros(n, dtype=torch.bool, device=centers.device)
                 if object_token_mask is None else object_token_mask.bool())
        if region_mask is None:
            region_mask = torch.zeros(n, k, dtype=torch.bool, device=centers.device)
            if mask_regions and self.mask_ratio > 0:
                count = int(k * self.mask_ratio)
                order = torch.rand(n, k, device=centers.device).argsort(-1)
                region_mask.scatter_(1, order[:, :count], True)
        else:
            region_mask = region_mask.bool().clone()
            if region_mask.shape != (n, k):
                raise ValueError('Regional mask must match [objects,anchors]')
        region_mask = region_mask | whole[:, None]
        visible = ~region_mask
        counts = visible.sum(-1)
        if ((counts == 0) & ~whole).any():
            raise ValueError('Every non-hidden object needs a visible region')
        # Encode visible regions only: no hidden points in pooling, no shared BN.
        local_features = None
        if visible.any():
            features = self.point_mlp(layout['local_points'][visible] / self.metric_scale)
            local_features = self.local_norm(.5 * (features.amax(1) + features.mean(1)))
        content = self.mask_token.to(
            dtype=local_features.dtype if local_features is not None else self.mask_token.dtype
        ).expand(n, k, -1).clone()
        if local_features is not None:
            content[visible] = local_features
        weights = visible[..., None].to(content.dtype)
        mean = (content * weights).sum(1) / counts.clamp_min(1)[:, None]
        maximum = content.masked_fill(~visible[..., None], -torch.inf).amax(1)
        maximum = torch.where(whole[:, None], torch.zeros_like(maximum), maximum)
        global_feat = self.global_norm(.5 * (maximum + mean))
        global_feat = global_feat.masked_fill(whole[:, None], 0.)
        public = descriptor[:, :3].float()
        centers = torch.where(whole[:, None, None], public[:, None], centers)
        position = (centers - public[:, None]) / self.metric_scale
        tokens = content + self.position_proj(position) + self.visibility(region_mask.long())
        tokens = tokens.masked_fill(whole[:, None, None], 0.)
        # Keep legacy shape-statistic definitions, using OBSERVED anchor centers.
        # Whole-object hidden rows are all at the public object center.
        return dict(xyz=centers, features=tokens, global_feature=global_feat,
                    content=content.masked_fill(whole[:, None, None], 0.),
                    mask=region_mask, visible=visible,
                    indices=layout['anchor_indices'])


class RegionalMaskedRelationHead(GroundedRelationHead):
    """Same relation output/teacher objectives, opt-in local regional inputs."""
    def __init__(self, *args, region_neighbors=32, region_mask_ratio=.5,
                 pair_chunk_size=64, **kwargs):
        if kwargs.get('geometry_pose_mode', 'anchor_stats') != 'object_centers':
            raise ValueError('Regional head requires public-center (GT) 7D pose')
        super().__init__(*args, **kwargs)
        self.anchor_encoder = RegionalAnchorEncoder(
            kwargs.get('point_in_dim', 3), kwargs.get('point_dim', 128),
            kwargs.get('num_anchors', 48), region_neighbors, region_mask_ratio,
            self.geometry_pose_scale_m)
        self.pair_chunk_size = int(pair_chunk_size)
        if self.pair_chunk_size < 1:
            raise ValueError('Pair chunk size must be positive')

    def prepare_regions(self, *args, **kwargs):
        return self.anchor_encoder.prepare_regions(*args, **kwargs)

    def _encode_pairs(self, af, bf, ax, bx, geom, src_global, dst_global):
        ua, ub, joint = self.joint(af, bf, geom)
        pairs = self.field(ua, ub, ax, bx)
        query = F.normalize(self.q_proj(torch.cat([joint, src_global, dst_global], -1)), dim=-1)
        keys = F.normalize(self.e_proj(pairs), dim=-1)
        logits = torch.einsum('ed,ekld->ekl', query, keys) / self.tau
        attention = logits.flatten(1).softmax(-1).view_as(logits)
        pooled = torch.einsum('ekl,ekld->ed', attention, pairs)
        local = self.local_refine(torch.cat([self.joint_proj(joint), pooled], -1))
        # Dense pair features are transient; retaining E*48*48*128 defeats
        # checkpointing. Heatmaps remain available for inspection.
        return local, attention.detach(), logits.detach()

    def forward(self, object_points, edge_index, descriptor=None,
                endpoint_context_drop=0., object_token_mask=None,
                point_offsets=None, region_layout=None, mask_regions=False,
                region_mask=None):
        if descriptor is None:
            raise ValueError('Regional head requires public object centers')
        if region_layout is None:
            if mask_regions:
                raise ValueError('Training regional students require a shared full-view layout')
            region_layout = self.prepare_regions(object_points, descriptor, point_offsets)
        encoded = self.anchor_encoder(region_layout, descriptor, object_token_mask,
                                      mask_regions=mask_regions, region_mask=region_mask)
        xyz, feat, global_feat = encoded['xyz'], encoded['features'], encoded['global_feature']
        src, dst = edge_index
        # Counts are constant within each view, except whole-object masks.
        # Compute object statistics once, then form directed pair descriptors.
        visible = encoded['visible']
        counts = visible.sum(-1, keepdim=True)
        weight = visible[..., None].to(xyz.dtype)
        center = (xyz * weight).sum(1) / counts.clamp_min(1)
        hidden = counts == 0
        center = torch.where(hidden, descriptor[:, :3].float(), center)
        std = (((xyz - center[:, None]).square() * weight).sum(1)
               / counts.clamp_min(1)).sqrt().clamp_min(1e-6)
        low = xyz.masked_fill(~visible[..., None], torch.inf).amin(1)
        high = xyz.masked_fill(~visible[..., None], -torch.inf).amax(1)
        low, high = torch.where(hidden, center, low), torch.where(hidden, center, high)
        dims = (high - low).clamp_min(1e-6)
        delta = center[dst] - center[src]
        dim_ratio = torch.log((dims[dst] + 1e-6) / (dims[src] + 1e-6))
        std_ratio = torch.log((std[dst] + 1e-6) / (std[src] + 1e-6))
        gap = torch.where(delta >= 0, low[dst] - high[src], low[src] - high[dst]) / (
            .5 * (dims[src] + dims[dst])).clamp_min(1e-6)
        overlap = (torch.minimum(high[src], high[dst]) - torch.maximum(low[src], low[dst])).clamp_min(0) / torch.minimum(dims[src], dims[dst]).clamp_min(1e-6)
        pose_delta = descriptor[dst, :3].float() - descriptor[src, :3].float()
        distance = pose_delta.norm(dim=-1, keepdim=True)
        pose = torch.cat([pose_delta / self.geometry_pose_scale_m,
                          pose_delta / distance.clamp_min(1e-6),
                          torch.log1p(distance / self.geometry_pose_scale_m)], -1)
        shape = torch.cat([dim_ratio, std_ratio, gap, overlap], -1)
        if object_token_mask is not None:
            incident = object_token_mask[src] | object_token_mask[dst]
            shape = shape.masked_fill(incident[:, None], 0.)
        geom = torch.cat([pose, shape], -1)
        sg, dg = global_feat[src], global_feat[dst]
        drop = float(endpoint_context_drop)
        if drop > 0:
            sg = sg * (torch.rand(len(src), 1, device=sg.device) >= drop)
            dg = dg * (torch.rand(len(dst), 1, device=dg.device) >= drop)
        outputs = []
        for start in range(0, len(src), self.pair_chunk_size):
            s, d = src[start:start + self.pair_chunk_size], dst[start:start + self.pair_chunk_size]
            inputs = (feat[s], feat[d], xyz[s], xyz[d], geom[start:start + len(s)],
                      sg[start:start + len(s)], dg[start:start + len(s)])
            if self.training and torch.is_grad_enabled():
                outputs.append(checkpoint(self._encode_pairs, *inputs,
                    use_reentrant=False, preserve_rng_state=True))
            else:
                outputs.append(self._encode_pairs(*inputs))
        if not outputs:
            raise ValueError('Regional relation head needs at least one directed edge')
        local, attention, logits = [torch.cat([row[i] for row in outputs]) for i in range(3)]
        geometry = self.geo_encoder(geom)
        if self.fusion_mode == 'unit_gated':
            geometry, local = F.normalize(geometry, dim=-1), F.normalize(local, dim=-1)
        gate = torch.sigmoid(self.gate(torch.cat([geometry, local], -1)))
        relation = F.normalize(self.out_norm(geometry + gate * local), dim=-1)
        return dict(relation=relation, r_geo=geometry, r_local=local, gate=gate,
                    pair_tokens=None, geometry=geom, logits=logits, attention=attention,
                    src_heat=attention.sum(-1), dst_heat=attention.sum(-2),
                    anchor_xyz=xyz, anchor_feature=feat, anchor_index=encoded['indices'],
                    object_global=global_feat, region_content=encoded['content'],
                    region_mask=encoded['mask'], region_layout=region_layout)
