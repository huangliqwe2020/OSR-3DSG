"""Scene-graph adapter around the project's existing Point-MAE encoder."""
import torch
import torch.nn as nn

def mae_patch_mask(centers, mask_ratio, mask_type='rand'):
    """Point-MAE mask budget: floor(ratio * G) whole FPS/KNN patches."""
    if not 0 <= float(mask_ratio) < 1:
        raise ValueError('MAE patch mask ratio must be in [0,1)')
    if mask_type not in ('rand', 'block'):
        raise ValueError('Point-MAE masking must be rand or block')
    batch, groups, _ = centers.shape
    count = int(float(mask_ratio) * groups)
    mask = torch.zeros(batch, groups, dtype=torch.bool, device=centers.device)
    if count:
        if mask_type == 'rand':
            order = torch.rand(batch, groups, device=centers.device).argsort(-1)
        else:
            seed = torch.randint(groups, (batch,), device=centers.device)
            anchor = centers[torch.arange(batch, device=centers.device), seed]
            order = (centers - anchor[:, None]).square().sum(-1).argsort(-1)
        mask.scatter_(1, order[:, :count], True)
    return mask


class ScenePointMAEEncoder(nn.Module):
    def __init__(self, checkpoint=None, output_dim=768, load_pretrained=True):
        super().__init__()
        from src.model.pointMAE.models.Point_MAE import PointTransformer
        self.encoder = PointTransformer()
        if load_pretrained:
            if not checkpoint:
                raise ValueError(
                    "A Point-MAE checkpoint is required when load_pretrained=True")
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            state = state.get("pointdif", state)
            source = {}
            for key, value in state.items():
                key = key.replace("module.", "")
                # The pre-training checkpoint stores the shared encoder under
                # mask_encoder; the fine-tuning PointTransformer expects it at
                # the module root.
                if key.startswith("mask_encoder."):
                    key = key[len("mask_encoder."):]
                if key.startswith("MAE_encoder."):
                    key = key[len("MAE_encoder."):]
                if key.startswith(("encoder.", "blocks.", "norm.", "pos_embed.")):
                    source[key] = value
            result = self.encoder.load_state_dict(source, strict=False)
            allowed_missing_prefixes = ("cls_token", "cls_pos", "cls_head_finetune")
            core_missing = [key for key in result.missing_keys
                            if not key.startswith(allowed_missing_prefixes)]
            if not source:
                raise RuntimeError("Point-MAE checkpoint did not contain encoder tensors")
            if core_missing:
                raise RuntimeError("Point-MAE checkpoint is missing core encoder tensors: "
                                   + ", ".join(core_missing))
            print("Point-MAE pretrained encoder loaded:", len(source),
                  "tensors; expected finetune-only missing:", len(result.missing_keys),
                  "unexpected:", len(result.unexpected_keys), flush=True)
        else:
            print("Point-MAE PointTransformer initialized from scratch; "
                  "no pretrained weights loaded.", flush=True)
        self.output = nn.Identity() if output_dim == 768 else nn.Linear(768, output_dim)

    def group_and_mask(self, points, mask_ratio=.8, output_points=None):
        """Use the historical PointNet local crop, without changing its budget.

        This optional input-space mask is separate from prepare_patch_view.
        With 1024 source points and output_points=205, ONLY those retained
        points reach both the relation field and the native MAE grouping.
        The ordinary encoder then forms its 64 KNN patches within that crop.
        """
        from src.model.pointnet_scene_encoder import fps_group_mask
        return fps_group_mask(points, mask_ratio, num_groups=32,
                              output_points=output_points)

    @torch.no_grad()
    def prepare_patch_view(self, points, mask_ratio=.8, mask_type='rand', precomputed_groups=None):
        if precomputed_groups is not None:
            groups, centers, indices = precomputed_groups
        else:
            xyz = points[:, :3].transpose(1, 2).contiguous()
            groups, centers, indices = self.encoder.group_divider(xyz, return_indices=True)
        mask = mae_patch_mask(centers, mask_ratio, mask_type)
        batch, _, size, _ = groups.shape
        visible_groups = groups[~mask].reshape(batch, -1, size, 3)
        visible_centers = centers[~mask].reshape(batch, -1, 3)
        visible_indices = indices[~mask].reshape(batch, -1).long()
        visible_points = (visible_groups + visible_centers[:, :, None]).reshape(batch, -1, 3)
        return dict(groups=visible_groups, centers=visible_centers,
                    point_indices=visible_indices, masked_patches=mask,
                    points=visible_points.transpose(1, 2).contiguous())

    def forward(self, points, patch_view=None, group_cache=None):
        if patch_view is None:
            return self.output(self.encoder(points[:, :3, :].transpose(1, 2).contiguous(), group_cache=group_cache))
        if 'precomputed_group' in patch_view:
            return self.output(self.encoder(
                points[:, :3, :].transpose(1, 2).contiguous(),
                group_cache=patch_view['precomputed_group']))
        groups, centers = patch_view['groups'], patch_view['centers']
        if len(groups) != len(points) or groups.shape[1] == 0:
            raise ValueError('Visible MAE patches must match the object batch')
        # Encode visible patches only, BEFORE patch-encoder BatchNorm and
        # Transformer attention. Never regroup a cropped or upsampled cloud.
        tokens = self.encoder.encoder(groups)
        cls = self.encoder.cls_token.expand(len(tokens), -1, -1)
        cls_pos = self.encoder.cls_pos.expand(len(tokens), -1, -1)
        position = self.encoder.pos_embed(centers)
        encoded = self.encoder.blocks(torch.cat((cls, tokens), 1),
                                      torch.cat((cls_pos, position), 1))
        encoded = self.encoder.norm(encoded)
        return self.output(torch.cat((encoded[:, 0], encoded[:, 1:].max(1).values), -1))
