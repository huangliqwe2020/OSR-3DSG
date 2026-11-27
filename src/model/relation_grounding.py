"""Geometry-prioritized, pair-conditioned relation field for 3DSSG."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def _safe_norm(x, dim=-1, keepdim=False, eps=1e-6):
    return torch.linalg.norm(x, dim=dim, keepdim=keepdim).clamp_min(eps)

def farthest_point_sample(xyz, num_anchors):
    num_obj, num_points, _ = xyz.shape
    if num_points == 0: raise ValueError("Cannot sample anchors from an empty point set.")
    k = min(num_anchors, num_points)
    if xyz.is_cuda:
        from pointnet2_ops import pointnet2_utils
        return pointnet2_utils.furthest_point_sample(xyz.float().contiguous(), k).long()
    centroids = torch.zeros(num_obj, k, dtype=torch.long, device=xyz.device)
    distance = torch.full((num_obj, num_points), 1e10, device=xyz.device)
    farthest = torch.zeros(num_obj, dtype=torch.long, device=xyz.device)
    batch = torch.arange(num_obj, dtype=torch.long, device=xyz.device)
    for i in range(k):
        centroids[:, i] = farthest
        centroid = xyz[batch, farthest].unsqueeze(1)
        distance = torch.minimum(distance, ((xyz - centroid) ** 2).sum(-1))
        farthest = distance.max(-1).indices
    return centroids

def gather_anchor_tokens(xyz, feat, num_anchors):
    idx = farthest_point_sample(xyz, num_anchors)
    return (torch.gather(xyz, 1, idx.unsqueeze(-1).expand(-1, -1, xyz.shape[-1])),
            torch.gather(feat, 1, idx.unsqueeze(-1).expand(-1, -1, feat.shape[-1])), idx)

def object_stats(xyz, eps=1e-6):
    center = xyz.mean(-2); std = xyz.std(-2, unbiased=False).clamp_min(eps)
    xyz_min, xyz_max = xyz.amin(-2), xyz.amax(-2)
    return center, std, xyz_min, xyz_max, (xyz_max - xyz_min).clamp_min(eps)

def pair_geometry(src_xyz, dst_xyz, eps=1e-6, *, src_center=None,
                  dst_center=None, pose_scale_m=1.0):
    """Local shape statistics, optionally with stable public-center pose.

    Fields0:7 can use complete-object centers and a fixed metric scale;
    fields7:19 always describe the supplied visible anchors. The default
    retains legacy checkpoint geometry exactly.
    """
    sc, ss, smin, smax, sd = object_stats(src_xyz, eps); tc, ts, tmin, tmax, td = object_stats(dst_xyz, eps)
    delta = tc - sc; scale = (0.5 * (sd.norm(dim=-1) + td.norm(dim=-1))).clamp_min(eps)
    delta_norm = delta / scale[..., None]; direction = delta / _safe_norm(delta, dim=-1, keepdim=True, eps=eps)
    distance = torch.log1p(delta.norm(dim=-1) / scale)[..., None]
    dim_ratio = torch.log((td + eps) / (sd + eps)); std_ratio = torch.log((ts + eps) / (ss + eps))
    gap = torch.where(delta >= 0, tmin - smax, smin - tmax) / (0.5 * (sd + td)).clamp_min(eps)
    overlap = (torch.minimum(smax, tmax) - torch.maximum(smin, tmin)).clamp_min(0) / torch.minimum(sd, td).clamp_min(eps)
    if (src_center is None) != (dst_center is None):
        raise ValueError('Both source and destination centers are required')
    if src_center is not None:
        if src_center.shape != sc.shape or dst_center.shape != tc.shape:
            raise ValueError('Public centers must match [edges,3]')
        if not math.isfinite(float(pose_scale_m)) or float(pose_scale_m) <= 0:
            raise ValueError('Pose scale must be a positive finite meter value')
        pose_delta = dst_center - src_center
        pose_distance = pose_delta.norm(dim=-1, keepdim=True)
        delta_norm = pose_delta / float(pose_scale_m)
        direction = pose_delta / _safe_norm(pose_delta, dim=-1, keepdim=True, eps=eps)
        distance = torch.log1p(pose_distance / float(pose_scale_m))
    return torch.cat([delta_norm, direction, distance, dim_ratio, std_ratio, gap, overlap], -1)

class ObjectAnchorEncoder(nn.Module):
    def __init__(self, in_dim=3, point_dim=128, num_anchors=24):
        super().__init__(); self.num_anchors = num_anchors
        self.point_mlp = nn.Sequential(nn.Linear(in_dim, 64), nn.GELU(), nn.Linear(64, point_dim), nn.GELU(), nn.Linear(point_dim, point_dim))
        self.global_norm = nn.LayerNorm(point_dim)
    def forward(self, object_points, descriptor=None, point_offsets=None):
        points = object_points.transpose(1, 2).contiguous(); local_xyz = points[..., :3]
        scale = _safe_norm(local_xyz.amax(1) - local_xyz.amin(1), dim=-1, keepdim=True)
        point_input = points.clone(); point_input[..., :3] = local_xyz / scale[:, None, :]
        point_feat = self.point_mlp(point_input); global_feat = self.global_norm(0.5 * (point_feat.max(1).values + point_feat.mean(1)))
        world_xyz = local_xyz + descriptor[:, None, :3] if descriptor is not None else local_xyz
        if point_offsets is not None:
            # PointNet keeps centered crops; anchors retain their true location
            # inside the complete object's coordinate frame.
            world_xyz = world_xyz + point_offsets[:, None, :]
        ax, af, ai = gather_anchor_tokens(world_xyz, point_feat, self.num_anchors)
        return ax, af, global_feat, ai

class JointPairTransformer(nn.Module):
    def __init__(self, dim=128, heads=4, layers=2):
        super().__init__(); layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, 0.1, "gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers); self.rel_token = nn.Parameter(torch.zeros(1, 1, dim)); nn.init.normal_(self.rel_token, std=0.02)
        self.geo_proj = nn.Sequential(nn.Linear(19, dim), nn.GELU(), nn.Linear(dim, dim)); self.role = nn.Parameter(torch.zeros(1, 2, dim)); nn.init.normal_(self.role, std=0.02)
    def forward(self, src, dst, geom):
        b, k = src.shape[:2]; tokens = torch.cat([self.rel_token.expand(b, -1, -1), self.geo_proj(geom).unsqueeze(1), src + self.role[:, :1], dst + self.role[:, 1:]], 1)
        out = self.encoder(tokens); return out[:, 2:2+k], out[:, 2+k:], out[:, 0]

class LocalPairRelationField(nn.Module):
    def __init__(self, dim=128, pair_dim=128):
        super().__init__(); self.rel_pos = nn.Sequential(nn.Linear(4, dim), nn.GELU(), nn.Linear(dim, dim)); self.pair_mlp = nn.Sequential(nn.Linear(dim * 5, pair_dim * 2), nn.GELU(), nn.Linear(pair_dim * 2, pair_dim))
    def forward(self, ua, ub, xyz_a, xyz_b):
        delta = xyz_b[:, None] - xyz_a[:, :, None]
        pe = self.rel_pos(torch.cat([delta, delta.norm(dim=-1, keepdim=True)], -1))
        # Exact linear decomposition of pair_mlp[0]([ai, bj, bj - ai, ai * bj, pe])
        # avoids materializing the [E, K, K, 5*D] concatenation and saves 24x FLOPs on ua/ub.
        lin0, act, lin1 = self.pair_mlp[0], self.pair_mlp[1], self.pair_mlp[2]
        d = ua.shape[-1]
        w = lin0.weight
        w_a = w[:, :d] - w[:, 2 * d:3 * d]
        w_b = w[:, d:2 * d] + w[:, 2 * d:3 * d]
        w_ab = w[:, 3 * d:4 * d]
        w_pe = w[:, 4 * d:]
        h = (F.linear(ua, w_a)[:, :, None]
             + F.linear(ub, w_b)[:, None, :]
             + F.linear(ua[:, :, None] * ub[:, None, :], w_ab)
             + F.linear(pe, w_pe, lin0.bias))
        return lin1(act(h))

class GroundedRelationHead(nn.Module):
    def __init__(self, point_in_dim=3, point_dim=128, rel_dim=128, inter_dim=64, geom_dim=19, num_anchors=24, tau=0.1, transformer_layers=2,
                 geometry_pose_mode='anchor_stats', geometry_pose_scale_m=1.0,
                 fusion_mode='legacy_gated'):
        super().__init__(); self.tau = tau; self.anchor_encoder = ObjectAnchorEncoder(point_in_dim, point_dim, num_anchors); self.joint = JointPairTransformer(point_dim, 4, transformer_layers); self.field = LocalPairRelationField(point_dim, rel_dim)
        if geometry_pose_mode not in ('anchor_stats', 'object_centers'):
            raise ValueError('Unknown geometry pose mode')
        if not math.isfinite(float(geometry_pose_scale_m)) or float(geometry_pose_scale_m) <= 0:
            raise ValueError('Geometry pose scale must be positive and finite')
        self.geometry_pose_mode = geometry_pose_mode
        self.geometry_pose_scale_m = float(geometry_pose_scale_m)
        if fusion_mode not in ('legacy_gated', 'unit_gated'):
            raise ValueError('Unknown relation fusion mode')
        self.fusion_mode = fusion_mode
        self.q_proj = nn.Linear(point_dim * 3, rel_dim); self.e_proj = nn.Linear(rel_dim, rel_dim); self.joint_proj = nn.Linear(point_dim, rel_dim); self.local_refine = nn.Sequential(nn.Linear(rel_dim * 2, rel_dim * 2), nn.GELU(), nn.Linear(rel_dim * 2, rel_dim))
        self.geo_encoder = nn.Sequential(nn.Linear(geom_dim, rel_dim), nn.LayerNorm(rel_dim), nn.GELU(), nn.Linear(rel_dim, rel_dim)); self.gate = nn.Linear(rel_dim * 2, rel_dim); nn.init.constant_(self.gate.bias, -2.0); self.out_norm = nn.LayerNorm(rel_dim)
    def forward(self, object_points, edge_index, descriptor=None,
                endpoint_context_drop=0.0, object_token_mask=None,
                point_offsets=None):
        if point_offsets is not None and object_token_mask is not None:
            # A hidden crop must not reveal its location within the object.
            point_offsets = point_offsets.masked_fill(object_token_mask[:, None], 0.)
        xyz, feat, global_feat, anchor_index = self.anchor_encoder(
            object_points, descriptor, point_offsets=point_offsets)
        src, dst = edge_index
        if object_token_mask is not None:
            feat = feat.masked_fill(object_token_mask[:, None, None], 0.0)
            global_feat = global_feat.masked_fill(object_token_mask[:, None], 0.0)
        ax, bx, af, bf = xyz[src], xyz[dst], feat[src], feat[dst]
        if self.geometry_pose_mode == 'object_centers':
            if descriptor is None or descriptor.shape[0] != len(object_points) or descriptor.shape[1] < 3:
                raise ValueError('Stable pose requires original object centers in descriptor')
            geom = pair_geometry(ax, bx, src_center=descriptor[src, :3],
                                 dst_center=descriptor[dst, :3],
                                 pose_scale_m=self.geometry_pose_scale_m)
        else:
            geom = pair_geometry(ax, bx)
        if object_token_mask is not None:
            incident = object_token_mask[src] | object_token_mask[dst]
            if self.geometry_pose_mode == 'object_centers':
                # Keep public pose unchanged, without a crop-dependent scale.
                # Hidden endpoint shape must not re-enter through these fields.
                geom = torch.cat((geom[:, :7], geom[:, 7:].masked_fill(
                    incident[:, None], 0.)), dim=-1)
            else:
                # Legacy behavior: visible endpoint scales or unit coordinates.
                known = ~object_token_mask
                extents = (xyz.amax(1) - xyz.amin(1)).norm(dim=-1)
                scales = extents * known.to(extents.dtype)
                counts = known[src].to(extents.dtype) + known[dst].to(extents.dtype)
                scale = torch.where(counts > 0, (scales[src] + scales[dst]) / counts.clamp_min(1),
                                    torch.ones_like(counts)).clamp_min(1e-3)
                centers = xyz.mean(1) if descriptor is None else descriptor[:, :3]
                delta = centers[dst] - centers[src]
                distance = delta.norm(dim=-1, keepdim=True)
                pose = torch.cat((delta / scale[:, None],
                                  delta / distance.clamp_min(1e-6),
                                  torch.log1p(distance / scale[:, None]),
                                  torch.zeros_like(geom[:, 7:])), dim=-1)
                geom = torch.where(incident[:, None], pose, geom)
        ua, ub, r_joint = self.joint(af, bf, geom)
        pair_tokens = self.field(ua, ub, ax, bx)
        # During shortcut-resistant pre-training, randomly hide the global
        # endpoint summaries used by the attention query.  Local anchor-pair
        # evidence and metric geometry remain available, so this removes the
        # easiest object-category/co-occurrence shortcut without corrupting
        # the relation itself.  Evaluation and downstream inference use 0.
        src_global, dst_global = global_feat[src], global_feat[dst]
        drop = float(endpoint_context_drop)
        if drop > 0:
            src_keep = (torch.rand(src_global.shape[0], 1,
                                   device=src_global.device) >= drop)
            dst_keep = (torch.rand(dst_global.shape[0], 1,
                                   device=dst_global.device) >= drop)
            src_global = src_global * src_keep.to(src_global.dtype)
            dst_global = dst_global * dst_keep.to(dst_global.dtype)
        q_context = torch.cat([r_joint, src_global, dst_global], -1)
        q = F.normalize(self.q_proj(q_context), dim=-1)
        e = F.normalize(self.e_proj(pair_tokens), dim=-1)
        e_num, k_a, k_b, _ = pair_tokens.shape
        logits = torch.bmm(e.reshape(e_num, k_a * k_b, -1), q.unsqueeze(-1)).view(e_num, k_a, k_b) / self.tau
        attention = torch.softmax(logits.flatten(1), -1).view_as(logits)
        r_pair = torch.bmm(attention.reshape(e_num, 1, k_a * k_b), pair_tokens.reshape(e_num, k_a * k_b, -1)).squeeze(1)
        r_local = self.local_refine(torch.cat([self.joint_proj(r_joint), r_pair], -1))
        r_geo = self.geo_encoder(geom)
        if self.fusion_mode == 'unit_gated':
            # Normalize before BOTH the gate and the sum. Growing a branch's
            # amplitude must not let it bypass the learned [0,1] local gate.
            # No affine scales here: the geometry branch remains a unit anchor.
            r_geo = F.normalize(r_geo, dim=-1)
            r_local = F.normalize(r_local, dim=-1)
        gate = torch.sigmoid(self.gate(torch.cat([r_geo, r_local], -1)))
        relation = F.normalize(self.out_norm(r_geo + gate * r_local), dim=-1)
        return {"relation": relation, "r_geo": r_geo, "r_local": r_local, "gate": gate, "pair_tokens": pair_tokens, "geometry": geom, "logits": logits, "attention": attention, "src_heat": attention.sum(-1), "dst_heat": attention.sum(-2), "anchor_xyz": xyz, "anchor_feature": feat, "anchor_index": anchor_index, "object_global": global_feat}

def interpolate_anchor_heat_to_points(points_xyz, anchor_xyz, anchor_heat, k=3, eps=1e-6):
    k = min(k, anchor_xyz.shape[0]); dist = torch.cdist(points_xyz[None], anchor_xyz[None])[0]; nn_dist, nn_idx = dist.topk(k, -1, largest=False); weights = 1 / nn_dist.clamp_min(eps); weights = weights / weights.sum(-1, keepdim=True).clamp_min(eps)
    return (weights * anchor_heat[nn_idx]).sum(-1) / anchor_heat.max().clamp_min(eps)

def explain_relation_edge(object_points, descriptor, edge_index, relation_out, edge_id, k=3):
    """Return the decision-path heatmaps and strongest joint pair tokens."""
    points = object_points.transpose(1, 2).contiguous(); local_xyz = points[..., :3]
    world_xyz = local_xyz + descriptor[:, None, :3] if descriptor is not None else local_xyz
    src_obj, dst_obj = edge_index[:, edge_id]
    xyz = relation_out["anchor_xyz"]; attn = relation_out["attention"][edge_id]
    src_heat, dst_heat = relation_out["src_heat"][edge_id], relation_out["dst_heat"][edge_id]
    src_dense = interpolate_anchor_heat_to_points(world_xyz[src_obj], xyz[src_obj], src_heat, k=k)
    dst_dense = interpolate_anchor_heat_to_points(world_xyz[dst_obj], xyz[dst_obj], dst_heat, k=k)
    flat = attn.flatten().topk(min(16, attn.numel())).indices
    pairs = torch.stack([flat // attn.shape[1], flat % attn.shape[1]], -1)
    return {"src_object": src_obj, "dst_object": dst_obj,
            "src_points_xyz": world_xyz[src_obj], "dst_points_xyz": world_xyz[dst_obj],
            "src_point_heat": src_dense, "dst_point_heat": dst_dense,
            "top_anchor_pairs": pairs, "top_anchor_pair_scores": attn.flatten()[flat]}
