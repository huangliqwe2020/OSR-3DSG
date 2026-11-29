PointTransformerEncoder = None  # Non-exported optional backbone.
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR,LinearLR, SequentialLR

from src.model.model_utils.model_base import BaseModel
from src.model.model_utils.network_MMG import MMG
from src.model.model_utils.network_PointNet import (PointNetfeat,PointNetCls,
                                                    PointNetRelCls,
                                                    PointNetRelClsMulti)
from src.model.relation_grounding import GroundedRelationHead
from src.model.toll_geometry import preprocess_object_descriptor, object_spatial_features
from src.utils.eva_utils_acc import (evaluate_topk_object,
                                     evaluate_topk_predicate,
                                     evaluate_triplet_topk, get_gt,
                                     classification_recall_metrics)
from src.utils import op_utils


class StatisticalRelationMLP(torch.nn.Module):
    """Encode the baseline directed 11-D pair statistics into an edge token."""

    def __init__(self, input_dim=11, hidden_dim=256, output_dim=512,
                 dropout=0.1):
        super().__init__()
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, output_dim),
            torch.nn.LayerNorm(output_dim),
            torch.nn.GELU(),
        )

    def forward(self, edge_statistics):
        if edge_statistics.ndim == 3:
            if edge_statistics.shape[-1] != 1:
                raise ValueError(
                    "Expected edge statistics shaped [E,D,1], got "
                    f"{tuple(edge_statistics.shape)}")
            edge_statistics = edge_statistics.squeeze(-1)
        if edge_statistics.ndim != 2:
            raise ValueError(
                "Expected edge statistics shaped [E,D], got "
                f"{tuple(edge_statistics.shape)}")
        # Protect the MLP from degenerate zero-size boxes without changing the
        # baseline descriptor definition for ordinary samples.
        edge_statistics = torch.nan_to_num(
            edge_statistics, nan=0.0, posinf=20.0, neginf=-20.0)
        return self.encoder(edge_statistics)


class Mmgnet(BaseModel):
    def __init__(self, config, num_obj_class, num_rel_class, dim_descriptor=11):
        '''
        3d cat location, 2d
        '''

        super().__init__('Mmgnet', config)

        self.mconfig = mconfig = config.MODEL
        with_bn = mconfig.WITH_BN
        self.object_feature_mode = mconfig.get('OBJECT_FEATURE_MODE', 'legacy8')
        if self.object_feature_mode not in ('legacy8', 'toll11'):
            raise ValueError('OBJECT_FEATURE_MODE must be legacy8 or toll11')

        dim_point = 3
        if mconfig.USE_RGB:
            dim_point += 3
        if mconfig.USE_NORMAL:
            dim_point += 3

        dim_f_spatial = dim_descriptor
        dim_point_rel = dim_f_spatial

        self.dim_point = dim_point
        self.dim_edge = dim_point_rel
        self.num_class = num_obj_class
        self.num_rel = num_rel_class
        self.flow = 'target_to_source'
        self.clip_feat_dim = self.config.MODEL.clip_feat_dim
        dim_point_feature = 768
        self.momentum = 0.1
        self.model_pre = None

        if mconfig.get("OBJECT_BACKBONE", "pointtransformer") == "pointmae":
            # knn_cuda asserts that CUDA is available at import time. Keep
            # this optional backbone lazy so CPU tooling and other backbones
            # can still import the model and show CLI/help information.
            from src.model.pointMAE_scene_encoder import ScenePointMAEEncoder
            self.obj_encoder = ScenePointMAEEncoder(
                mconfig.get("POINT_MAE_CHECKPOINT", None),
                output_dim=768,
                load_pretrained=bool(
                    mconfig.get("POINT_MAE_LOAD_PRETRAINED", True)),
                use_patch_normals=bool(
                    mconfig.get("POINT_MAE_PATCH_NORMALS", False)))
        elif PointTransformerEncoder is not None and mconfig.get("OBJECT_BACKBONE", "pointtransformer") == "pointtransformer":
            self.obj_encoder = PointTransformerEncoder(in_channels=dim_point, latent_dim=768)
        elif mconfig.get("OBJECT_BACKBONE", "pointtransformer") == "pointnet":
            from src.model.pointnet_scene_encoder import ScenePointNetEncoder
            self.obj_encoder = ScenePointNetEncoder(
                num_groups=int(mconfig.get("POINTNET_NUM_GROUPS", 32)),
                global_feat=True, batch_norm=with_bn, point_size=dim_point,
                input_transform=False,
                feature_transform=mconfig.feature_transform,
                out_size=dim_point_feature,
                implementation=mconfig.get('POINTNET_IMPLEMENTATION', 'legacy_adapter3'))
        else:
            self.obj_encoder = PointNetfeat(
                global_feat=True,
                batch_norm=with_bn,
                point_size=dim_point,
                input_transform=False,
                feature_transform=mconfig.feature_transform,
                out_size=dim_point_feature)

        self.relation_encoder_type = str(
            mconfig.get("RELATION_ENCODER", "grounded_relation_field")
        ).lower()
        if self.relation_encoder_type == "grounded_relation_field":
            rel_dim = int(mconfig.get("grounded_rel_dim", 128))
            rel_point_dim = int(mconfig.get("grounded_point_dim", 128))
            rel_inter_dim = int(mconfig.get("grounded_inter_dim", 64))
            rel_num_anchors = int(mconfig.get("grounded_num_anchors", 64))
            rel_tau = float(mconfig.get("grounded_tau", 0.2))
            self.grounded_rel_head = GroundedRelationHead(
                point_in_dim=dim_point,
                point_dim=rel_point_dim,
                rel_dim=rel_dim,
                inter_dim=rel_inter_dim,
                num_anchors=rel_num_anchors,
                tau=rel_tau,
                geometry_pose_mode=mconfig.get('grounded_pose_mode', 'anchor_stats'),
                geometry_pose_scale_m=mconfig.get('grounded_pose_scale_m', 1.0),
                fusion_mode=mconfig.get('grounded_fusion_mode', 'legacy_gated'),
            )
            self.rel_feature_proj = torch.nn.Sequential(
                torch.nn.Linear(rel_dim, 512),
                torch.nn.LayerNorm(512),
                torch.nn.GELU(),
                torch.nn.Linear(512, 512),
            )
            self.local_rel_feature_proj = torch.nn.Sequential(
                torch.nn.Linear(rel_dim, 512), torch.nn.LayerNorm(512),
                torch.nn.GELU(), torch.nn.Linear(512, 512)
            )
            self.local_rel_predictor_3d = PointNetRelClsMulti(
                num_rel_class, in_size=512, batch_norm=with_bn, drop_out=True
            ) if mconfig.multi_rel_outputs else PointNetRelCls(
                num_rel_class, in_size=512, batch_norm=with_bn, drop_out=True
            )
        elif self.relation_encoder_type == "statistical_mlp":
            self.rel_encoder_3d = StatisticalRelationMLP(
                input_dim=dim_point_rel,
                hidden_dim=int(mconfig.get("RELATION_MLP_HIDDEN_DIM", 256)),
                output_dim=512,
                dropout=float(mconfig.get("RELATION_MLP_DROPOUT", 0.1)),
            )
        else:
            raise ValueError(
                "MODEL.RELATION_ENCODER must be 'grounded_relation_field' "
                f"or 'statistical_mlp', got {self.relation_encoder_type!r}")
        self.last_relation_out = None

        self.mmg = MMG(
            dim_node=512,
            dim_edge=512,
            dim_atten=self.mconfig.DIM_ATTEN,
            depth=self.mconfig.N_LAYERS,
            num_heads=self.mconfig.NUM_HEADS,
            aggr=self.mconfig.GCN_AGGR,
            flow=self.flow,
            attention=self.mconfig.ATTENTION,
            use_edge=self.mconfig.USE_GCN_EDGE,
            DROP_OUT_ATTEN=self.mconfig.DROP_OUT_ATTEN,
            SELF_ATTN_DROPOUT=self.mconfig.get("MMG_SELF_ATTN_DROPOUT", .1),
            MMG_RESIDUAL=self.mconfig.get("MMG_RESIDUAL", False),
            MMG_EDGE_RESIDUAL=self.mconfig.get("MMG_EDGE_RESIDUAL", True),
            MMG_RESIDUAL_MODE=self.mconfig.get("MMG_RESIDUAL_MODE", "learnable"),
            MMG_RESIDUAL_INIT=self.mconfig.get("MMG_RESIDUAL_INIT", 0.05),
            MMG_NODE_RESIDUAL_MAX=self.mconfig.get(
                "MMG_NODE_RESIDUAL_MAX", None),
            MMG_EDGE_RESIDUAL_MAX=self.mconfig.get(
                "MMG_EDGE_RESIDUAL_MAX", None))

        self.obj_logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        object_stats_dim = 11 if self.object_feature_mode == 'toll11' else 8
        self.mlp_3d = torch.nn.Sequential(
            torch.nn.Linear(768, 512 - object_stats_dim),
            torch.nn.BatchNorm1d(512 - object_stats_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(float(mconfig.get('OBJECT_MLP_DROPOUT', 0.1)))
        )

        self.obj_predictor_3d = PointNetCls(num_obj_class, in_size=512,
                                         batch_norm=with_bn, drop_out=True)

        if mconfig.multi_rel_outputs:
            self.rel_predictor_3d = PointNetRelClsMulti(
                num_rel_class,
                in_size=512,
                batch_norm=with_bn, drop_out=True)
        else:
            self.rel_predictor_3d = PointNetRelCls(
                num_rel_class,
                in_size=512,
                batch_norm=with_bn, drop_out=True)

        self.init_weight()

        self.freeze_pretrained_features = bool(
            mconfig.get("FREEZE_PRETRAIN_FEATURES", False))
        self._frozen_feature_module_names = ()
        if self.freeze_pretrained_features:
            # The local projection is part of a newly initialized classifier,
            # not an exported pretrained feature module.
            head_names = {
                "obj_predictor_3d", "rel_predictor_3d",
                "local_rel_feature_proj", "local_rel_predictor_3d",
            }
            for name, parameter in self.named_parameters():
                parameter.requires_grad_(
                    name.split(".", 1)[0] in head_names or
                    name == "obj_logit_scale")
            self._frozen_feature_module_names = tuple(
                name for name in self._modules if name not in head_names)
            self.train(self.training)

        mmg_obj, mmg_rel = [], []
        for name, para in self.mmg.named_parameters():
            if 'nn_edge' in name:
                mmg_rel.append(para)
            else:
                mmg_obj.append(para)

        # self.config.W_DECAY = 1e-5

        optimizer_groups = [
            {'params': self.obj_encoder.parameters(), 'lr': float(config.LR), 'weight_decay': self.config.W_DECAY,
             'amsgrad': self.config.AMSGRAD},
            {'params': mmg_obj, 'lr': float(config.LR)/4, 'weight_decay': self.config.W_DECAY,
             'amsgrad': self.config.AMSGRAD},
            {'params': mmg_rel, 'lr': float(config.LR)/2, 'weight_decay': self.config.W_DECAY,
             'amsgrad': self.config.AMSGRAD},
            {'params': self.obj_predictor_3d.parameters(),'lr': float(config.LR),
             'weight_decay': self.config.W_DECAY, 'amsgrad': self.config.AMSGRAD},
            {'params': self.rel_predictor_3d.parameters(), 'lr': float(config.LR), 'weight_decay': self.config.W_DECAY,
             'amsgrad': self.config.AMSGRAD},
            {'params': self.mlp_3d.parameters(), 'lr': float(config.LR), 'weight_decay': self.config.W_DECAY,
             'amsgrad': self.config.AMSGRAD},
            {'params': self.obj_logit_scale, 'lr': float(config.LR), 'weight_decay': self.config.W_DECAY,
             'amsgrad': self.config.AMSGRAD},
        ]
        if self.relation_encoder_type == "grounded_relation_field":
            optimizer_groups[1:1] = [
                {'params': self.grounded_rel_head.parameters(), 'lr': float(config.LR),
                 'weight_decay': self.config.W_DECAY, 'amsgrad': self.config.AMSGRAD},
                {'params': self.rel_feature_proj.parameters(), 'lr': float(config.LR),
                 'weight_decay': self.config.W_DECAY, 'amsgrad': self.config.AMSGRAD},
                {'params': self.local_rel_feature_proj.parameters(), 'lr': float(config.LR),
                 'weight_decay': self.config.W_DECAY, 'amsgrad': self.config.AMSGRAD},
                {'params': self.local_rel_predictor_3d.parameters(), 'lr': float(config.LR),
                 'weight_decay': self.config.W_DECAY, 'amsgrad': self.config.AMSGRAD},
            ]
        else:
            optimizer_groups.insert(1, {
                'params': self.rel_encoder_3d.parameters(),
                'lr': float(config.LR),
                'weight_decay': self.config.W_DECAY,
                'amsgrad': self.config.AMSGRAD,
            })
        if self.freeze_pretrained_features:
            for group in optimizer_groups:
                params = group['params']
                if isinstance(params, torch.Tensor):
                    params = [params]
                group['params'] = [p for p in params if p.requires_grad]
            optimizer_groups = [g for g in optimizer_groups if g['params']]
        self.optimizer = optim.AdamW(optimizer_groups)
        
        self.lr_scheduler = CosineAnnealingLR(self.optimizer, T_max=self.config.max_iteration, last_epoch=-1) #2.5580e-04
        self.optimizer.zero_grad()

    def train(self, mode=True):
        """Keep the entire frozen feature path in eval, including BN/dropout."""
        super().train(mode)
        for name in getattr(self, "_frozen_feature_module_names", ()):
            getattr(self, name).eval()
        return self

    def init_weight(self):
        torch.nn.init.xavier_uniform_(self.mlp_3d[0].weight)

        self.obj_logit_scale.requires_grad = True

    def update_model_pre(self, new_model):
        self.model_pre = new_model

    def get_label_weight(self, obj_label_path, rel_label_path):

        self.obj_label_list = []
        self.rel_label_list = []
        self.clip_model, preprocess = clip.load("ViT-B/32", device='cuda')

        for param in self.clip_model.parameters():
            param.requires_grad = False

        with open(obj_label_path, "r") as f:
            data = f.readlines()
        for line in data:
            self.obj_label_list.append(line.strip())

        with open(rel_label_path, "r") as f:
            data = f.readlines()
        for line in data:
            self.rel_label_list.append(line.strip())

        # get norm clip weight
        obj_prompt = torch.cat([clip.tokenize(f"a photo of a {c}") for c in self.obj_label_list]).cuda()
        rel_prompt = torch.cat([clip.tokenize(f"{c}") for c in self.rel_label_list]).cuda()

        with torch.no_grad():
            obj_text_features = self.clip_model.encode_text(obj_prompt)
            rel_text_features = self.clip_model.encode_text(rel_prompt)

        obj_text_features = obj_text_features / obj_text_features.norm(dim=-1, keepdim=True)
        rel_text_features = rel_text_features / rel_text_features.norm(dim=-1, keepdim=True)

        return obj_text_features.float(), rel_text_features.float()

    def get_rel_emb(self, objs_target, rels_target, edges):

        target_rel_tokens, target_rel_feats = [], []
        rel_index = []
        for edge_index in range(len(edges)):
            idx_eo = edges[edge_index][0]
            idx_os = edges[edge_index][1]
            target_eo = self.obj_label_list[objs_target[idx_eo]]
            target_os = self.obj_label_list[objs_target[idx_os]]
            assert rels_target.ndim == 2
            if rels_target[edge_index].sum() == 0:
                target_rel_tokens.append(
                    clip.tokenize(f"the {target_eo} and the {target_os} has no relation in the point cloud"))
                rel_index.append(edge_index)
            else:
                for i in range(rels_target.shape[-1]):
                    if rels_target[edge_index][i] == 1:
                        target_rel = self.rel_label_list[i]
                        # target_rel_tokens.append(clip.tokenize(f"a {target_eo} is {target_rel} a {target_os}"))
                        target_rel_tokens.append(
                            clip.tokenize(f"a point cloud of a {target_eo} {target_rel} a {target_os}"))
                        rel_index.append(edge_index)

        prompt_features = torch.cat(target_rel_tokens).cuda()
        with torch.no_grad():
            triplet_feats = self.clip_model.encode_text(prompt_features)

        # deal with multi label
        for edge_index in range(len(edges)):
            multi_rel_idxs = torch.where(torch.tensor(rel_index) == edge_index)[0]
            target_rel_feats.append(triplet_feats[multi_rel_idxs].reshape(len(multi_rel_idxs), 512).mean(0))

        assert len(target_rel_feats) == len(edges)
        target_rel_feats = torch.vstack(target_rel_feats)
        target_rel_feats = target_rel_feats / target_rel_feats.norm(dim=-1, keepdim=True)

        return target_rel_feats.float()

    def cosine_loss(self, A, B, t=1):
        return torch.clamp(t - F.cosine_similarity(A, B, dim=-1), min=0).mean()

    def generate_object_pair_features(self, obj_feats, edges_feats, edge_indice):
        obj_pair_feats = []
        for (edge_feat, edge_index) in zip(edges_feats, edge_indice.t()):
            obj_pair_feats.append(torch.cat([obj_feats[edge_index[0]], obj_feats[edge_index[1]], edge_feat], dim=-1))
        obj_pair_feats = torch.vstack(obj_pair_feats)
        return obj_pair_feats

    def compute_triplet_loss(self, obj_logits_3d, rel_cls_3d, obj_logits_2d, rel_cls_2d, edge_indices):
        triplet_loss = []
        obj_logits_3d_softmax = F.softmax(obj_logits_3d, dim=-1)
        obj_logits_2d_softmax = F.softmax(obj_logits_2d, dim=-1)
        for idx, i in enumerate(edge_indices):
            obj_score_3d = obj_logits_3d_softmax[i[0]]
            obj_score_2d = obj_logits_2d_softmax[i[0]]
            sub_score_3d = obj_logits_3d_softmax[i[1]]
            sub_score_2d = obj_logits_2d_softmax[i[1]]
            rel_score_3d = rel_cls_3d[idx]
            rel_score_2d = rel_cls_2d[idx]
            node_score_3d = torch.einsum('n,m->nm', obj_score_3d, sub_score_3d)
            node_score_2d = torch.einsum('n,m->nm', obj_score_2d, sub_score_2d)
            triplet_score_3d = torch.einsum('nl,m->nlm', node_score_3d, rel_score_3d).reshape(-1)
            triplet_score_2d = torch.einsum('nl,m->nlm', node_score_2d, rel_score_2d).reshape(-1)
            triplet_loss.append(F.l1_loss(triplet_score_3d, triplet_score_2d.detach(), reduction='sum'))

            # return torch.sum(torch.tensor(triplet_loss))
        return torch.mean(torch.tensor(triplet_loss))

    def forward(self, obj_points, edge_indices, descriptor=None, batch_ids=None, istrain=False):

        # obj_feature = self.obj_encoder(obj_points.permute(0,2,1).contiguous())
        obj_feature = self.obj_encoder(obj_points)
        obj_feature = self.mlp_3d(obj_feature)

        if self.mconfig.USE_SPATIAL:
            if self.object_feature_mode == 'toll11':
                tmp = object_spatial_features(preprocess_object_descriptor(
                    descriptor, center=bool(self.mconfig.get("CENTER_OBJECT_DESCRIPTORS", True)), batch_ids=batch_ids))
            else:
                tmp = descriptor[:, 3:].clone()
                tmp[:, 6:] = tmp[:, 6:].clamp_min(1e-6).log()  # volume/length
            obj_feature = torch.cat([obj_feature, tmp], dim=-1)

        if self.relation_encoder_type == "grounded_relation_field":
            relation_out = self.grounded_rel_head(
                obj_points, edge_indices, descriptor)
            self.last_relation_out = relation_out
            rel_feature_3d = self.rel_feature_proj(relation_out["relation"])
            local_rel_cls_3d = self.local_rel_predictor_3d(
                self.local_rel_feature_proj(relation_out["r_local"])
            )
        else:
            # Baseline statistical relation modeling: form one directed 11-D
            # descriptor for each object pair, then encode it with an MLP.
            with torch.no_grad():
                edge_statistics = op_utils.Gen_edge_descriptor(
                    flow=self.flow)(descriptor, edge_indices)
            rel_feature_3d = self.rel_encoder_3d(edge_statistics)
            local_rel_cls_3d = None
            self.last_relation_out = None

        obj_center = descriptor[:, :3].clone()
        gcn_obj_feature_3d, gcn_edge_feature_3d = self.mmg(obj_feature, rel_feature_3d, edge_indices, batch_ids, obj_center,
                       descriptor.clone(), istrain=istrain)

        rel_cls_3d = self.rel_predictor_3d(gcn_edge_feature_3d)

        logit_scale = self.obj_logit_scale.exp()

        obj_logits_3d = logit_scale * self.obj_predictor_3d(
            gcn_obj_feature_3d / gcn_obj_feature_3d.norm(dim=-1, keepdim=True))

        if istrain:
            return obj_logits_3d, rel_cls_3d, local_rel_cls_3d, logit_scale
        else:
            return obj_logits_3d, rel_cls_3d

    def forward1(self, obj_points, edge_indices, descriptor=None, batch_ids=None, istrain=False):

        obj_feature = self.obj_encoder(obj_points)

        obj_feature = self.mlp_3d(obj_feature)

        if self.mconfig.USE_SPATIAL:
            if self.object_feature_mode == 'toll11':
                tmp = object_spatial_features(preprocess_object_descriptor(
                    descriptor, center=bool(self.mconfig.get("CENTER_OBJECT_DESCRIPTORS", True)), batch_ids=batch_ids))
            else:
                tmp = descriptor[:, 3:].clone()
                tmp[:, 6:] = tmp[:, 6:].clamp_min(1e-6).log()  # volume/length
            obj_feature = torch.cat([obj_feature, tmp], dim=-1)

        if self.relation_encoder_type == "grounded_relation_field":
            relation_out = self.grounded_rel_head(
                obj_points, edge_indices, descriptor)
            self.last_relation_out = relation_out
            rel_feature_3d = self.rel_feature_proj(relation_out["relation"])
        else:
            with torch.no_grad():
                edge_statistics = op_utils.Gen_edge_descriptor(
                    flow=self.flow)(descriptor, edge_indices)
            rel_feature_3d = self.rel_encoder_3d(edge_statistics)
            self.last_relation_out = None

        obj_center = descriptor[:, :3].clone()
        gcn_obj_feature_3d, gcn_edge_feature_3d = self.mmg(obj_feature, rel_feature_3d, edge_indices, batch_ids, obj_center,
                       descriptor.clone(), istrain=istrain)

        gcn_obj_feature_3d = self.mlp_obj_forBT(gcn_obj_feature_3d)
        # gcn_edge_feature_3d = self.mlp_edge_forBT(gcn_edge_feature_3d)

        # edge_low = self.rel_predictor_3d.forward1(gcn_edge_feature_3d)

        triplet_feats = self.generate_object_pair_features(gcn_obj_feature_3d,gcn_edge_feature_3d,edge_indices)

        return gcn_obj_feature_3d, gcn_edge_feature_3d, triplet_feats

    def process_train(self, obj_points, gt_cls, descriptor, gt_rel_cls, edge_indices, batch_ids=None,
                      with_log=False, ignore_none_rel=False, weights_obj=None, weights_rel=None):
        self.iteration += 1

        obj_logits_3d, rel_cls_3d, local_rel_cls_3d, obj_logit_scale = self(
            obj_points, edge_indices.t().contiguous(), descriptor, batch_ids, istrain=True)

        # compute loss for obj
        loss_obj_3d = F.cross_entropy(obj_logits_3d, gt_cls)

        # compute loss for rel
        if self.mconfig.multi_rel_outputs:
            if self.mconfig.WEIGHT_EDGE == 'BG':
                if self.mconfig.w_bg != 0:
                    weight = self.mconfig.w_bg * (1 - gt_rel_cls) + (1 - self.mconfig.w_bg) * gt_rel_cls
                else:
                    weight = None
            elif self.mconfig.WEIGHT_EDGE == 'DYNAMIC':
                batch_mean = torch.sum(gt_rel_cls, dim=(0))
                zeros = (gt_rel_cls.sum(-1) == 0).sum().unsqueeze(0)
                batch_mean = torch.cat([zeros, batch_mean], dim=0)
                weight = torch.abs(
                    1.0 / (torch.log(batch_mean + 1) + 1))  # +1 to prevent 1 /log(1) = inf
                if ignore_none_rel:
                    weight[0] = 0
                    weight *= 1e-2  # reduce the weight from ScanNet
                    # print('set weight of none to 0')
                if 'NONE_RATIO' in self.mconfig:
                    weight[0] *= self.mconfig.NONE_RATIO

                weight[torch.where(weight == 0)] = weight[0].clone() if not ignore_none_rel else 0  # * 1e-3
                weight = weight[1:]
            elif self.mconfig.WEIGHT_EDGE == 'OCCU':
                weight = weights_rel
            elif self.mconfig.WEIGHT_EDGE == 'NONE':
                weight = None
            else:
                raise NotImplementedError("unknown weight_edge type")

            loss_rel_3d = F.binary_cross_entropy(rel_cls_3d, gt_rel_cls, weight=weight)
            if local_rel_cls_3d is None:
                loss_local_rel = loss_rel_3d.new_zeros(())
            else:
                loss_local_rel = F.binary_cross_entropy(
                    local_rel_cls_3d, gt_rel_cls, weight=weight)
        else:
            if self.mconfig.WEIGHT_EDGE == 'DYNAMIC':
                one_hot_gt_rel = torch.nn.functional.one_hot(gt_rel_cls, num_classes=self.num_rel)
                batch_mean = torch.sum(one_hot_gt_rel, dim=(0), dtype=torch.float)
                weight = torch.abs(1.0 / (torch.log(batch_mean + 1) + 1))  # +1 to prevent 1 /log(1) = inf
                if ignore_none_rel:
                    weight[0] = 0  # assume none is the first relationship
                    weight *= 1e-2  # reduce the weight from ScanNet
            elif self.mconfig.WEIGHT_EDGE == 'OCCU':
                weight = weights_rel
            elif self.mconfig.WEIGHT_EDGE == 'BG':
                if self.mconfig.w_bg != 0:
                    weight = self.mconfig.w_bg * (1 - gt_rel_cls) + (1 - self.mconfig.w_bg) * gt_rel_cls
                else:
                    weight = None
            elif self.mconfig.WEIGHT_EDGE == 'NONE':
                weight = None
            else:
                raise NotImplementedError("unknown weight_edge type")

            if 'ignore_entirely' in self.mconfig and (self.mconfig.ignore_entirely and ignore_none_rel):
                loss_rel_2d = loss_rel_3d = torch.zeros(1, device=rel_cls_3d.device, requires_grad=False)
            else:
                loss_rel_3d = F.nll_loss(rel_cls_3d, gt_rel_cls, weight=weight)
                if local_rel_cls_3d is None:
                    loss_local_rel = loss_rel_3d.new_zeros(())
                else:
                    loss_local_rel = F.nll_loss(
                        local_rel_cls_3d, gt_rel_cls, weight=weight)

        lambda_r = 1.0
        lambda_o = self.mconfig.lambda_o
        lambda_max = max(lambda_r, lambda_o)
        lambda_r /= lambda_max
        lambda_o /= lambda_max



        lambda_local = float(self.mconfig.get('lambda_local_rel', 0.3))
        loss = lambda_o * loss_obj_3d + 3 * lambda_r * (loss_rel_3d + lambda_local * loss_local_rel)
        self.backward(loss)

        # compute 3d metric
        # These legacy rank metrics iterate over Python scalars. Copy their
        # inputs once: indexing CUDA labels inside the loops otherwise forces
        # thousands of device synchronizations per batch. Losses and backward
        # above still run on the original device with the original tensors.
        metric_obj = obj_logits_3d.detach().cpu()
        metric_rel = rel_cls_3d.detach().cpu()
        metric_gt_obj = gt_cls.detach().cpu()
        metric_gt_rel = gt_rel_cls.detach().cpu()
        metric_edges = edge_indices.detach().cpu()
        top_k_obj = evaluate_topk_object(metric_obj, metric_gt_obj, topk=11)
        gt_edges = get_gt(metric_gt_obj, metric_gt_rel, metric_edges, self.mconfig.multi_rel_outputs)

        top_k_rel,_ = evaluate_topk_predicate(metric_rel, gt_edges, self.mconfig.multi_rel_outputs, topk=6)

        recall_metrics, self.last_train_metric_counts = classification_recall_metrics(
            top_k_obj, top_k_rel)


        log = [("train/rel_loss", loss_rel_3d.detach().item()),
               ("train/local_rel_loss", loss_local_rel.detach().item()),
               ("train/obj_loss", loss_obj_3d.detach().item()),
               ("train/logit_scale", obj_logit_scale.detach().item()),
               ("train/loss", loss.detach().item()),
               ]
        log.extend(recall_metrics.items())
        return log

    def process_val(self, obj_points, gt_cls, descriptor, gt_rel_cls, edge_indices, batch_ids=None,
                    with_log=False, use_triplet=False):

        obj_logits_3d, rel_cls_3d = self(obj_points, edge_indices.t().contiguous(), descriptor,
                                                                    batch_ids, istrain=False)
        # Keep the relation probabilities for the explainability dump. The
        # visualization must compare model evidence with the model prediction,
        # rather than showing GT labels alone.
        self.last_relation_pred = rel_cls_3d.detach()
        qwe = torch.where(rel_cls_3d!=0)
        # compute metric
        metric_obj = obj_logits_3d.detach().cpu()
        metric_rel = rel_cls_3d.detach().cpu()
        metric_gt_obj = gt_cls.detach().cpu()
        metric_gt_rel = gt_rel_cls.detach().cpu()
        metric_edges = edge_indices.detach().cpu()
        top_k_obj = evaluate_topk_object(metric_obj, metric_gt_obj, topk=11)
        gt_edges = get_gt(metric_gt_obj, metric_gt_rel, metric_edges, self.mconfig.multi_rel_outputs)

        top_k_rel, scene_accuracy = evaluate_topk_predicate(metric_rel, gt_edges,
                                                            self.mconfig.multi_rel_outputs, topk=6)

        if use_triplet:
            top_k_triplet, cls_matrix, sub_scores, obj_scores, rel_scores = evaluate_triplet_topk(
                metric_obj, metric_rel, gt_edges, metric_edges,
                self.mconfig.multi_rel_outputs, topk=101, use_clip=True, obj_topk=top_k_obj)
        else:
            top_k_triplet = [101]
            cls_matrix = None
            sub_scores = None
            obj_scores = None
            rel_scores = None

        return top_k_obj, top_k_rel, top_k_triplet, cls_matrix, sub_scores, obj_scores, rel_scores, scene_accuracy

    def backward(self, loss):
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        # update lr
        self.lr_scheduler.step()
