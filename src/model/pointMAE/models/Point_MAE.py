import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_

from src.model.pointMAE.utils import misc
from src.model.pointMAE.utils.checkpoint import get_missing_parameters_message, get_unexpected_parameters_message
from src.model.pointMAE.utils.logger import *


@torch.no_grad()
def compute_patch_normals(neighborhood, center):
    """Estimate deterministic outward-oriented unit surface normals per KNN patch.

    Args:
        neighborhood: [B, G, M, 3] local point coordinates centered at patch center.
        center: [B, G, 3] patch centers in centered object coordinates.
    Returns:
        normals: [B, G, 3] unit surface normals in the same dtype as neighborhood.
    """
    with torch.amp.autocast(device_type=neighborhood.device.type, enabled=False):
        pts = neighborhood.float()
        d = pts - pts.mean(dim=2, keepdim=True)
        m = max(int(pts.shape[2]) - 1, 1)
        cov = torch.matmul(d.transpose(-2, -1), d) / float(m)
        eye = torch.eye(3, device=cov.device, dtype=cov.dtype)
        cov = 0.5 * (cov + cov.transpose(-2, -1)) + 1e-6 * eye
        _, eigvecs = torch.linalg.eigh(cov)
        normals = eigvecs[..., :, 0]
        normals = F.normalize(normals, dim=-1, eps=1e-6)
        # Consistently orient normals outward relative to object centroid.
        dot = (normals * center.float()).sum(dim=-1, keepdim=True)
        sign = torch.where(dot >= 0.0, 1.0, -1.0)
        return (normals * sign).to(neighborhood.dtype)


class Encoder(nn.Module):   ## Embedding module
    def __init__(self, encoder_channel, in_chans=3):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.in_chans = int(in_chans)
        self.first_conv = nn.Sequential(
            nn.Conv1d(self.in_chans, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.encoder_channel, 1)
        )

    def forward(self, point_groups):
        '''
            point_groups : B G N C (C=3 or 6 with patch normals)
            -----------------
            feature_global : B G C_out
        '''
        bs, g, n, c = point_groups.shape
        # Kernel-size-1 Conv1d is mathematically identical to channels-last F.linear,
        # avoiding cuDNN 1D-conv overhead and workspace spikes (~3.6x faster on Ampere).
        x = point_groups.reshape(bs * g * n, c)
        c0, bn1, _, c3 = self.first_conv
        x = F.linear(x, c0.weight.squeeze(-1), c0.bias)
        x = F.batch_norm(x, bn1.running_mean, bn1.running_var, bn1.weight, bn1.bias,
                         bn1.training, bn1.momentum, bn1.eps)
        x = F.relu(x, inplace=True)
        x = F.linear(x, c3.weight.squeeze(-1), c3.bias).reshape(bs * g, n, 256)
        feature_global = x.amax(dim=1, keepdim=True)
        x = torch.cat([feature_global.expand(-1, n, -1), x], dim=-1).reshape(bs * g * n, 512)
        s0, sbn1, _, s3 = self.second_conv
        x = F.linear(x, s0.weight.squeeze(-1), s0.bias)
        x = F.batch_norm(x, sbn1.running_mean, sbn1.running_var, sbn1.weight, sbn1.bias,
                         sbn1.training, sbn1.momentum, sbn1.eps)
        x = F.relu(x, inplace=True)
        x = F.linear(x, s3.weight.squeeze(-1), s3.bias).reshape(bs, g, n, self.encoder_channel)
        return x.amax(dim=2)


class Group(nn.Module):  # FPS + KNN
    def __init__(self, num_group, group_size):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size
        self.knn = None

    def forward(self, xyz, return_indices=False):
        '''
            input: B N 3
            ---------------------------
            output: B G M 3
            center : B G 3
        '''
        # Native FPS/KNN extensions expect FP32 coordinates, including under AMP.
        xyz = xyz.float().contiguous()
        batch_size, num_points, _ = xyz.shape
        # fps the centers out
        if xyz.is_cuda:
            center = misc.fps(xyz, self.num_group) # B G 3
        else:
            from src.model.relation_grounding import farthest_point_sample
            indices = farthest_point_sample(xyz, self.num_group)
            center = xyz.gather(1, indices[..., None].expand(-1, -1, 3))
        # knn to get the neighborhood (torch.cdist with MM is ~397x faster than knn_cuda on Ampere and exact)
        if xyz.is_cuda:
            idx = torch.cdist(center, xyz, compute_mode='use_mm_for_euclid_dist').topk(
                self.group_size, largest=False
            ).indices # B G M
        else:
            idx = torch.cdist(center, xyz).topk(self.group_size, largest=False).indices
        assert idx.size(1) == self.num_group
        assert idx.size(2) == self.group_size
        group_indices = idx
        idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
        idx = idx + idx_base
        idx = idx.view(-1)
        neighborhood = xyz.view(batch_size * num_points, -1)[idx, :]
        neighborhood = neighborhood.view(batch_size, self.num_group, self.group_size, 3).contiguous()
        # normalize
        neighborhood = neighborhood - center.unsqueeze(2)
        if return_indices:
            return neighborhood, center, group_indices
        return neighborhood, center


## Transformers
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        dropout_p = self.attn_drop.p if self.training else 0.0
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, scale=self.scale)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)

        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        
    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=768, depth=4, num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.):
        super().__init__()
        
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, 
                drop_path = drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
                )
            for i in range(depth)])

    def forward(self, x, pos):
        for _, block in enumerate(self.blocks):
            if (getattr(self, 'gradient_checkpointing', False)
                    and self.training and torch.is_grad_enabled()):
                # These Transformer blocks use LayerNorm (no mutable BN
                # statistics). Preserve dropout/DropPath RNG on recomputation.
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(block, x + pos, use_reentrant=False,
                               preserve_rng_state=True)
            else:
                x = block(x + pos)
        return x




# Pretrain model


# @MODELS.register_module()

# model : {
#   NAME: PointTransformer,
#   trans_dim: 384,
#   depth: 12,
#   drop_path_rate: 0.1,
#   cls_dim: 40,
#   num_heads: 6,
#   group_size: 32,
#   num_group: 64,
#   encoder_dims: 384,
# }

# finetune model
# @MODELS.register_module()
class PointTransformer(nn.Module):
    def __init__(self, use_patch_normals=False, **kwargs):
        super().__init__()

        self.trans_dim = 384
        self.depth = 12
        self.drop_path_rate = 0.1
        self.cls_dim = 40
        self.num_heads = 6

        self.group_size = 32
        self.num_group = 64
        self.encoder_dims = 384
        self.use_patch_normals = bool(use_patch_normals)
        in_chans = 6 if self.use_patch_normals else 3

        self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)

        self.encoder = Encoder(encoder_channel=self.encoder_dims, in_chans=in_chans)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
        self.cls_pos = nn.Parameter(torch.randn(1, 1, self.trans_dim))

        self.pos_embed = nn.Sequential(
            nn.Linear(in_chans, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim)
        )

        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]
        self.blocks = TransformerEncoder(
            embed_dim=self.trans_dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads,
        )

        self.norm = nn.LayerNorm(self.trans_dim)

        self.cls_head_finetune = nn.Sequential(
                nn.Linear(self.trans_dim * 2, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(256, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(256, self.cls_dim)
            )

        self.build_loss_func()

        trunc_normal_(self.cls_token, std=.02)
        trunc_normal_(self.cls_pos, std=.02)

    def build_loss_func(self):
        self.loss_ce = nn.CrossEntropyLoss()

    def get_loss_acc(self, ret, gt):
        loss = self.loss_ce(ret, gt.long())
        pred = ret.argmax(-1)
        acc = (pred == gt).sum() / float(gt.size(0))
        return loss, acc * 100

    def load_model_from_ckpt(self, bert_ckpt_path):
        if bert_ckpt_path is not None:
            ckpt = torch.load(bert_ckpt_path)
            base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}

            for k in list(base_ckpt.keys()):
                if k.startswith('MAE_encoder') :
                    base_ckpt[k[len('MAE_encoder.'):]] = base_ckpt[k]
                    del base_ckpt[k]
                elif k.startswith('base_model'):
                    base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
                    del base_ckpt[k]

            incompatible = self.load_state_dict(base_ckpt, strict=False)

            if incompatible.missing_keys:
                print_log('missing_keys', logger='Transformer')
                print_log(
                    get_missing_parameters_message(incompatible.missing_keys),
                    logger='Transformer'
                )
            if incompatible.unexpected_keys:
                print_log('unexpected_keys', logger='Transformer')
                print_log(
                    get_unexpected_parameters_message(incompatible.unexpected_keys),
                    logger='Transformer'
                )

            print_log(f'[Transformer] Successful Loading the ckpt from {bert_ckpt_path}', logger='Transformer')
        else:
            print_log('Training from scratch!!!', logger='Transformer')
            self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def encode_patches(self, neighborhood, center):
        if self.use_patch_normals:
            normals = compute_patch_normals(neighborhood, center)
            n_pts = neighborhood.shape[2]
            group_in = torch.cat(
                (neighborhood, normals.unsqueeze(2).expand(-1, -1, n_pts, -1)),
                dim=-1,
            )
            pos_in = torch.cat((center, normals), dim=-1)
        else:
            group_in = neighborhood
            pos_in = center
        group_input_tokens = self.encoder(group_in)  # B G C

        cls_tokens = self.cls_token.expand(group_input_tokens.size(0), -1, -1)
        cls_pos = self.cls_pos.expand(group_input_tokens.size(0), -1, -1)

        pos = self.pos_embed(pos_in)

        x = torch.cat((cls_tokens, group_input_tokens), dim=1)
        pos = torch.cat((cls_pos, pos), dim=1)
        # transformer
        x = self.blocks(x, pos)
        x = self.norm(x)
        concat_f = torch.cat([x[:, 0], x[:, 1:].max(1)[0]], dim=-1)
        return concat_f

    def forward(self, pts, group_cache=None):
        if group_cache is not None:
            neighborhood, center = group_cache
        else:
            neighborhood, center = self.group_divider(pts)
        return self.encode_patches(neighborhood, center)
