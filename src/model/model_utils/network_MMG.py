
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.model_utils.network_util import (MLP, Aggre_Index, Gen_Index,
                                                build_mlp)
from src.model.transformer.attention import MultiHeadAttention


class GraphEdgeAttenNetwork(torch.nn.Module):
    def __init__(self, num_heads, dim_node, dim_edge, dim_atten, aggr= 'max', use_bn=False,
                 flow='target_to_source',attention = 'fat',use_edge:bool=True, **kwargs):
        super().__init__() #  "Max" aggregation.
        self.name = 'edgeatten'
        self.dim_node=dim_node
        self.dim_edge=dim_edge
        self.index_get = Gen_Index(flow=flow)
        if attention == 'fat':        
            self.index_aggr = Aggre_Index(aggr=aggr,flow=flow)
        elif attention == 'distance':
            aggr = 'add'
            self.index_aggr = Aggre_Index(aggr=aggr,flow=flow)
        else:
            raise NotImplementedError()

        self.edgeatten = MultiHeadedEdgeAttention(
            dim_node=dim_node,dim_edge=dim_edge,dim_atten=dim_atten,
            num_heads=num_heads,use_bn=use_bn,attention=attention,use_edge=use_edge, **kwargs)
        self.prop = build_mlp([dim_node+dim_atten, dim_node+dim_atten, dim_node],
                            do_bn= use_bn, on_last=False)

    def forward(self, x, edge_feature, edge_index, weight=None, istrain=False,
                edge_active_mask=None):
        assert x.ndim == 2
        assert edge_feature.ndim == 2
        x_i, x_j = self.index_get(x, edge_index)
        xx, gcn_edge_feature, prob = self.edgeatten(x_i, edge_feature, x_j, weight, istrain=istrain)

        if edge_active_mask is not None:
            active = edge_active_mask.bool()
            if active.any():
                xx = self.index_aggr(xx[active], edge_index[:, active],
                                     dim_size=x.shape[0])
            else:
                xx = x.new_zeros(x.shape[0], xx.shape[-1])
            # Inactive edges remain pure context-mask tokens.  In particular,
            # their updated features cannot carry endpoint nodes into a later
            # GCN layer.
            gcn_edge_feature = torch.where(
                active[:, None], gcn_edge_feature, edge_feature)
        else:
            xx = self.index_aggr(xx, edge_index, dim_size = x.shape[0])
        xx = self.prop(torch.cat([x,xx],dim=1))

        return xx, gcn_edge_feature
  

class MultiHeadedEdgeAttention(torch.nn.Module):
    def __init__(self, num_heads: int, dim_node: int, dim_edge: int, dim_atten: int, use_bn=False,
                 attention = 'fat', use_edge:bool = True, **kwargs):
        super().__init__()
        assert dim_node % num_heads == 0
        assert dim_edge % num_heads == 0
        assert dim_atten % num_heads == 0
        self.name = 'MultiHeadedEdgeAttention'
        self.dim_node=dim_node
        self.dim_edge=dim_edge
        self.d_n = d_n = dim_node // num_heads
        self.d_e = d_e = dim_edge // num_heads
        self.d_o = d_o = dim_atten // num_heads
        self.num_heads = num_heads
        self.use_edge = use_edge
        self.nn_edge = build_mlp([dim_node*2+dim_edge,(dim_node+dim_edge),dim_edge],
                          do_bn= use_bn, on_last=False)
        self.mask_obj = 0.5
        
        DROP_OUT_ATTEN = None
        if 'DROP_OUT_ATTEN' in kwargs:
            DROP_OUT_ATTEN = kwargs['DROP_OUT_ATTEN']
            # print('drop out in',self.name,'with value',DROP_OUT_ATTEN)
        
        self.attention = attention
        assert self.attention in ['fat']
        
        if self.attention == 'fat':
            if use_edge:
                self.nn = MLP([d_n+d_e, d_n+d_e, d_o],do_bn=use_bn,drop_out = DROP_OUT_ATTEN)
            else:
                self.nn = MLP([d_n, d_n*2, d_o],do_bn=use_bn,drop_out = DROP_OUT_ATTEN)
                
            self.proj_edge  = build_mlp([dim_edge,dim_edge])
            self.proj_query = build_mlp([dim_node,dim_node])
            self.proj_value = build_mlp([dim_node,dim_atten])
        elif self.attention == 'distance':
            self.proj_value = build_mlp([dim_node,dim_atten])

        
    def forward(self, query, edge, value, weight=None, istrain=False):
        batch_dim = query.size(0)
        
        edge_feature = torch.cat([query, edge, value],dim=1)
        edge_feature = self.nn_edge(edge_feature)

        if self.attention == 'fat':
            value = self.proj_value(value)
            query = self.proj_query(query).view(batch_dim, self.d_n, self.num_heads)
            edge = self.proj_edge(edge).view(batch_dim, self.d_e, self.num_heads)
            if self.use_edge:
                prob = self.nn(torch.cat([query,edge],dim=1)) # b, dim, head    
            else:
                prob = self.nn(query) # b, dim, head 
            prob = prob.softmax(1)
            x = prob.reshape_as(value) * value
        
        elif self.attention == 'distance':
            raise NotImplementedError()
        
        else:
            raise NotImplementedError('')
        
        return x, edge_feature, prob
    
    
class MMG(torch.nn.Module):

    def __init__(self, dim_node, dim_edge, dim_atten, num_heads=1, aggr= 'max', 
                 use_bn=False,flow='target_to_source', attention = 'fat', 
                 hidden_size=512, depth=1, use_edge:bool=True, **kwargs,
                 ):
        
        super().__init__()

        self.num_heads = num_heads
        self.depth = depth

        # Optional residual transport is part of MMG itself so the exact
        # representation learned during self-supervision is also present
        # after exporting the MMG checkpoint for downstream fine-tuning.
        # It is opt-in to keep old configurations/checkpoints compatible.
        self.residual_enabled = bool(kwargs.get('MMG_RESIDUAL', False))
        # Separate opt-out for the final Edge transport; internal GNN edge
        # updates and Object transport remain identical. Default is legacy.
        self.edge_residual_enabled = bool(kwargs.get('MMG_EDGE_RESIDUAL', True))
        self.residual_mode = str(kwargs.get('MMG_RESIDUAL_MODE', 'learnable'))
        if self.residual_mode not in ('learnable', 'sum', 'riemannian_orthogonal', 'spectral_anchor'):
            raise ValueError('MMG_RESIDUAL_MODE must be learnable, sum, riemannian_orthogonal, or spectral_anchor')
        self.node_tangent_gate = None
        self.edge_tangent_gate = None
        self._last_riemannian_stats = {}
        if self.residual_enabled and self.residual_mode in ('learnable', 'riemannian_orthogonal', 'spectral_anchor'):
            residual_init = float(kwargs.get('MMG_RESIDUAL_INIT', 0.05))
            self.node_residual_max = kwargs.get(
                'MMG_NODE_RESIDUAL_MAX', None)
            self.edge_residual_max = kwargs.get(
                'MMG_EDGE_RESIDUAL_MAX', None)
            if self.residual_mode in ('riemannian_orthogonal', 'spectral_anchor'):
                if self.node_residual_max is None or float(self.node_residual_max) <= 0:
                    raise ValueError(f'{self.residual_mode} requires positive MMG_NODE_RESIDUAL_MAX')
                if self.edge_residual_enabled and (
                        self.edge_residual_max is None or float(self.edge_residual_max) <= 0):
                    raise ValueError(f'{self.residual_mode} requires positive MMG_EDGE_RESIDUAL_MAX')
            self.node_residual_scale = nn.Parameter(torch.tensor(
                self._residual_parameter_init(
                    residual_init, self.node_residual_max),
                dtype=torch.float32))
            self.edge_residual_scale = nn.Parameter(torch.tensor(
                self._residual_parameter_init(
                    residual_init, self.edge_residual_max),
                dtype=torch.float32))
            if self.residual_mode == 'riemannian_orthogonal':
                gate_hidden = int(kwargs.get('MMG_RIEMANNIAN_GATE_HIDDEN', 64))
                self.node_tangent_gate = self._build_tangent_gate(dim_node, gate_hidden)
                if self.edge_residual_enabled:
                    self.edge_tangent_gate = self._build_tangent_gate(dim_edge, gate_hidden)
        if self.residual_enabled:
            # Scheduled separately for the teacher; never an optimizer parameter.
            self.register_buffer('context_residual_weight', torch.tensor(1.))
            self.node_residual_norm = nn.LayerNorm(dim_node)
            self.edge_residual_norm = nn.LayerNorm(dim_edge)
            formula = (
                'formula=LayerNorm(pre+context_weight*post)' if self.residual_mode == 'sum'
                else 'formula=LayerNorm(sqrt(D)*(cos(theta)*x_hat+sin(theta)*p_perp_hat))'
                if self.residual_mode == 'riemannian_orthogonal'
                else 'formula=LayerNorm(mean_s(X)+cos(theta)*J_s(X)+sin(theta)*Delta_hat_s(P_perp))'
                if self.residual_mode == 'spectral_anchor'
                else 'formula=LayerNorm(pre+alpha*post)')
            print('MMG extra residual:', self.residual_mode,
                  formula,
                  'edge_extra_residual=' + str(self.edge_residual_enabled), flush=True)

        self.self_attn = nn.ModuleList(
            MultiHeadAttention(d_model=dim_node, d_k=dim_node // num_heads, d_v=dim_node // num_heads, h=num_heads,
                               dropout=float(kwargs.get("SELF_ATTN_DROPOUT", .1))) for i in range(depth))

        # self.cross_attn = nn.ModuleList(
        #     MultiHeadAttention(d_model=dim_node, d_k=dim_node // num_heads, d_v=dim_node // num_heads, h=num_heads) for i in range(depth))
        #
        # self.cross_attn_rel = nn.ModuleList(
        #     MultiHeadAttention(d_model=dim_edge, d_k=dim_edge // num_heads, d_v=dim_edge // num_heads, h=num_heads) for i in range(depth))
        
        self.gcn_3ds = torch.nn.ModuleList()
        
        for _ in range(self.depth):
            
            self.gcn_3ds.append(GraphEdgeAttenNetwork(
                            num_heads,
                            dim_node,
                            dim_edge,
                            dim_atten,
                            aggr,
                            use_bn=use_bn,
                            flow=flow,
                            attention=attention,
                            use_edge=use_edge,
                            **kwargs))
           
        self.self_attn_fc = nn.Sequential(  # 11 32 32 4(head)
            nn.Linear(4, 32),  # xyz, dist
            nn.ReLU(),
            nn.LayerNorm(32),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.LayerNorm(32),
            nn.Linear(32, num_heads)
        )
        
        self.drop_out = torch.nn.Dropout(kwargs['DROP_OUT_ATTEN'])

    @staticmethod
    def _residual_parameter_init(initial, maximum):
        """Return a parameter value that realizes the requested scale.

        A missing maximum keeps legacy tanh behavior and checkpoint semantics.
        Bounded experiments use ``maximum * sigmoid(parameter)`` so context can
        never overwrite the identity stream after long pre-training.
        """
        if maximum is None:
            return float(initial)
        maximum = float(maximum)
        initial = float(initial)
        if maximum <= 0 or not 0 < initial < maximum:
            raise ValueError(
                'bounded MMG residual requires 0 < MMG_RESIDUAL_INIT < max')
        probability = initial / maximum
        return float(torch.logit(torch.tensor(probability)).item())

    @staticmethod
    def _residual_value(parameter, maximum):
        if maximum is None:
            return torch.tanh(parameter)
        return float(maximum) * torch.sigmoid(parameter)

    @staticmethod
    def _build_tangent_gate(dim, hidden):
        gate = nn.Sequential(
            nn.Linear(2 * dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        # Zero-init final layer so initial geodesic angle equals MMG_RESIDUAL_INIT identically.
        nn.init.zeros_(gate[-1].weight)
        nn.init.zeros_(gate[-1].bias)
        return gate

    @staticmethod
    def _riemannian_orthogonal_transport(residual, raw, base_logit, maximum,
                                         gate, norm_layer, token_mask=None):
        """Geodesic tangent-space update on the centered hypersphere S^{D-2}.

        Projects zero-mean unit-norm raw GNN output `p_hat` onto T_{x_hat} S^{D-2}
        and applies bounded adaptive geodesic rotation:
            z_sphere = cos(theta_i) * x_hat + sin(theta_i) * p_perp_hat.
        Guarantees angle(z_i, z_j) >= angle(x_hat_i, x_hat_j) - 2 * maximum.
        """
        with torch.amp.autocast(device_type=residual.device.type, enabled=False):
            x = residual.float()
            p = raw.float()
            x_c = x - x.mean(dim=-1, keepdim=True)
            x_hat = x_c / torch.sqrt(x_c.square().sum(dim=-1, keepdim=True) + 1e-12)
            p_c = p - p.mean(dim=-1, keepdim=True)
            p_hat = p_c / torch.sqrt(p_c.square().sum(dim=-1, keepdim=True) + 1e-12)

            dot = (p_hat * x_hat).sum(dim=-1, keepdim=True)
            p_perp = p_hat - dot * x_hat
            p_perp_norm = torch.sqrt(p_perp.square().sum(dim=-1, keepdim=True) + 1e-12)
            p_perp_hat = p_perp / p_perp_norm

            gate_in = torch.cat((x_hat, p_perp_hat, dot), dim=-1)
            delta_logit = gate(gate_in)
            theta = float(maximum) * torch.sigmoid(base_logit.float() + delta_logit)
            valid_tangent = (p_perp_norm > 1e-5).to(x_hat.dtype)
            theta_eff = theta * valid_tangent

            z_sphere = torch.cos(theta_eff) * x_hat + torch.sin(theta_eff) * p_perp_hat
            transport = (z_sphere * math.sqrt(residual.shape[-1])).to(raw.dtype)

        if token_mask is not None:
            transport = torch.where(token_mask[:, None], raw, transport)

        with torch.no_grad():
            th_vals = theta_eff.squeeze(-1)
            dot_vals = dot.squeeze(-1).abs()
            if token_mask is not None:
                unmasked = ~token_mask
                if unmasked.any():
                    th_vals = th_vals[unmasked]
                    dot_vals = dot_vals[unmasked]
                else:
                    th_vals = th_vals[:0]
                    dot_vals = dot_vals[:0]
            if th_vals.numel() > 0:
                stats = {
                    'theta_mean': th_vals.mean(),
                    'theta_std': th_vals.std(unbiased=False),
                    'pre_post_abs_cos': dot_vals.mean(),
                }
            else:
                zero = residual.new_zeros(())
                stats = {
                    'theta_mean': zero,
                    'theta_std': zero,
                    'pre_post_abs_cos': zero,
                }
        return norm_layer(transport), stats

    @staticmethod
    def _spectral_anchor_transport(residual, raw, scale_param, maximum,
                                   norm_layer, group_ids=None, token_mask=None):
        """Scene-level orthogonal spectral anchoring on V_0^perp = range(J_s).

        For each scene s (computed strictly over unmasked elements):
            X_tilde_s = J_s X_s,  P_tilde_s = J_s P_s
            P_perp_s  = P_tilde_s - (<P_tilde_s, X_ref_s>_F / ||X_ref_s||_F^2) X_ref_s
            Delta_s   = (||X_ref_s||_F / ||P_perp_s||_F) * P_perp_s
            Z_raw_s   = mean_s(X_s) + cos(theta) * X_tilde_s + sin(theta) * Delta_s
        Exact mathematical invariants (per scene s):
            1. DC anchoring:         Pi_0(Z_raw_s) == Pi_0(X_s)
            2. Spectral isometry:    ||J_s Z_raw_s||_F == ||J_s X_s||_F
            3. Total norm identity:  ||Z_raw_s||_F == ||X_s||_F
            4. Antisymmetry intact:  J_s(e^-) == e^- for reverse edge pairs
        """
        n_total = residual.shape[0]
        if n_total == 0:
            zero = residual.new_zeros(())
            return norm_layer(raw), {
                'theta_mean': zero, 'pre_post_abs_cos': zero,
                'p_perp_energy_ratio': zero, 'active_scenes': zero,
            }

        with torch.amp.autocast(device_type=residual.device.type, enabled=False):
            theta = float(maximum) * torch.sigmoid(scale_param.float())
            x_fp32 = residual.float()
            p_fp32 = raw.float()

            unmasked = (~token_mask) if token_mask is not None else torch.ones(
                n_total, dtype=torch.bool, device=residual.device)
            unmasked_idx = torch.nonzero(unmasked, as_tuple=False).flatten()

            if unmasked_idx.numel() < 2:
                transport = raw if (token_mask is not None and token_mask.all()) else residual
                zero = residual.new_zeros(())
                fallback_stats = {
                    'theta_mean': theta.detach(), 'pre_post_abs_cos': zero,
                    'p_perp_energy_ratio': zero, 'active_scenes': zero,
                }
            else:
                fallback_stats = None
                x_u = x_fp32[unmasked_idx]
                p_u = p_fp32[unmasked_idx]
                if group_ids is None:
                    inv = torch.zeros(unmasked_idx.shape[0], dtype=torch.long, device=residual.device)
                    counts = torch.tensor([unmasked_idx.shape[0]], dtype=torch.long, device=residual.device)
                else:
                    g_u = group_ids[unmasked_idx].long()
                    _, inv, counts = torch.unique(g_u, return_inverse=True, return_counts=True)

                num_g = counts.shape[0]
                denom = counts.clamp_min(1).to(x_u.dtype)[:, None]

                # Per-scene DC means (on unmasked tokens only)
                x_sum = x_u.new_zeros((num_g, x_u.shape[-1]))
                x_sum.index_add_(0, inv, x_u)
                x_mean = x_sum / denom
                x_tilde = x_u - x_mean[inv]

                p_sum = p_u.new_zeros((num_g, p_u.shape[-1]))
                p_sum.index_add_(0, inv, p_u)
                p_mean = p_sum / denom
                p_tilde = p_u - p_mean[inv]

                # Detach anchor frame inside Gram-Schmidt projector so noisy GNN
                # projections never pollute Point-MAE / RelationHead gradients.
                x_ref = x_tilde.detach()
                x_ref_sq = x_u.new_zeros((num_g,))
                x_ref_sq.index_add_(0, inv, x_ref.square().sum(dim=-1))

                dot_px = x_u.new_zeros((num_g,))
                dot_px.index_add_(0, inv, (p_tilde * x_ref).sum(dim=-1))

                p_tilde_sq = x_u.new_zeros((num_g,))
                p_tilde_sq.index_add_(0, inv, p_tilde.square().sum(dim=-1))

                proj_coeff = dot_px / (x_ref_sq + 1e-12)
                p_perp = p_tilde - proj_coeff[inv, None] * x_ref

                p_perp_sq = x_u.new_zeros((num_g,))
                p_perp_sq.index_add_(0, inv, p_perp.square().sum(dim=-1))

                x_norm = torch.sqrt(x_ref_sq + 1e-12)
                p_perp_norm = torch.sqrt(p_perp_sq + 1e-12)
                p_tilde_norm = torch.sqrt(p_tilde_sq + 1e-12)

                # Valid scene guard: need >= 2 unmasked elements and non-degenerate energy
                valid_scene = (counts >= 2) & (x_norm > 1e-5) & (p_perp_norm > 1e-5 * x_norm)
                valid_row = valid_scene[inv].to(x_u.dtype)[:, None]

                scale = (x_norm / p_perp_norm) * valid_scene.to(x_u.dtype)
                delta_hat = scale[inv, None] * p_perp

                theta_row = theta * valid_row
                z_u = x_mean[inv] + torch.cos(theta_row) * x_tilde + torch.sin(theta_row) * delta_hat

                transport_fp32 = p_fp32.clone()
                transport_fp32[unmasked_idx] = z_u
                transport = transport_fp32.to(raw.dtype)

        if fallback_stats is not None:
            return norm_layer(transport), fallback_stats

        with torch.no_grad():
            if valid_scene.any():
                abs_cos = (dot_px[valid_scene].abs()
                           / (x_norm[valid_scene] * p_tilde_norm[valid_scene] + 1e-12)).mean()
                perp_ratio = (p_perp_norm[valid_scene] / (p_tilde_norm[valid_scene] + 1e-12)).mean()
            else:
                abs_cos = residual.new_zeros(())
                perp_ratio = residual.new_zeros(())
            stats = {
                'theta_mean': theta.detach(),
                'pre_post_abs_cos': abs_cos,
                'p_perp_energy_ratio': perp_ratio,
                'active_scenes': valid_scene.float().mean(),
            }
        return norm_layer(transport), stats

    def fuse_node(self, pre, raw, token_mask=None, group_ids=None):
        if self.residual_mode == 'spectral_anchor':
            fused, _ = self._spectral_anchor_transport(
                pre, raw, self.node_residual_scale, self.node_residual_max,
                self.node_residual_norm, group_ids=group_ids, token_mask=token_mask)
            return fused
        if self.residual_mode == 'riemannian_orthogonal':
            fused, _ = self._riemannian_orthogonal_transport(
                pre, raw, self.node_residual_scale, self.node_residual_max,
                self.node_tangent_gate, self.node_residual_norm, token_mask=token_mask)
            return fused
        node_transport = pre + self.node_context_scale() * raw
        if token_mask is not None:
            node_transport = torch.where(token_mask[:, None], raw, node_transport)
        return self.node_residual_norm(node_transport)

    def fuse_edge(self, pre, raw, token_mask=None, group_ids=None):
        if not self.edge_residual_enabled:
            return raw
        if self.residual_mode == 'spectral_anchor':
            fused, _ = self._spectral_anchor_transport(
                pre, raw, self.edge_residual_scale, self.edge_residual_max,
                self.edge_residual_norm, group_ids=group_ids, token_mask=token_mask)
            return fused
        if self.residual_mode == 'riemannian_orthogonal':
            fused, _ = self._riemannian_orthogonal_transport(
                pre, raw, self.edge_residual_scale, self.edge_residual_max,
                self.edge_tangent_gate, self.edge_residual_norm, token_mask=token_mask)
            return fused
        edge_transport = pre + self.edge_context_scale() * raw
        if token_mask is not None:
            edge_transport = torch.where(token_mask[:, None], raw, edge_transport)
        return self.edge_residual_norm(edge_transport)

    def node_context_scale(self):
        if self.residual_mode == 'sum':
            return self.context_residual_weight
        return self._residual_value(
            self.node_residual_scale, self.node_residual_max)

    def edge_context_scale(self):
        if self.residual_mode == 'sum':
            return self.context_residual_weight
        return self._residual_value(
            self.edge_residual_scale, self.edge_residual_max)
    
    
    @torch.no_grad()
    def set_context_residual_weight(self, value):
        value = float(value)
        if not self.residual_enabled or self.residual_mode != 'sum':
            raise ValueError('Scheduled context residual requires enabled sum mode')
        if not 0. <= value <= 1.:
            raise ValueError('Context residual weight must be finite and in [0,1]')
        self.context_residual_weight.fill_(value)

    @torch.no_grad()
    def set_spectral_anchor_angles(self, node_theta, edge_theta):
        """Set exact geodesic rotation angles for scheduled spectral_anchor mode."""
        if not self.residual_enabled or self.residual_mode != 'spectral_anchor':
            raise ValueError('Scheduled spectral anchor requires enabled spectral_anchor mode')
        node_logit = self._residual_parameter_init(float(node_theta), self.node_residual_max)
        self.node_residual_scale.fill_(node_logit)
        self.node_residual_scale.requires_grad_(False)
        if self.edge_residual_enabled:
            edge_logit = self._residual_parameter_init(float(edge_theta), self.edge_residual_max)
            self.edge_residual_scale.fill_(edge_logit)
            self.edge_residual_scale.requires_grad_(False)

    def forward(self, obj_feature_3d, edge_feature_3d, edge_index, batch_ids,
                obj_center=None, discriptor=None, istrain=False,
                edge_active_mask=None, topology_hops=1,
                object_token_mask=None, edge_token_mask=None,
                return_raw_node=False, return_raw_edge=False):

        residual_node = obj_feature_3d
        residual_edge = edge_feature_3d

        # compute weight for obj
        batched_self_attn = False
        if obj_center is not None and edge_active_mask is None:
            # Batched per-scene self-attention: mathematically equivalent to
            # block-diagonal [1, N_K, N_K] attention, without the Python loop
            # or cross-scene wasted FLOPs.
            sid = batch_ids[:, 0].long() if batch_ids.ndim > 1 else batch_ids.long()
            batch_size = int(sid.max().item()) + 1
            counts = torch.bincount(sid, minlength=batch_size)
            max_n = int(counts.max().item())
            N_K = obj_feature_3d.shape[0]
            device = obj_feature_3d.device
            if N_K == 0 or max_n == 0:
                obj_mask = None
                obj_distance_weight = None
                attention_matrix_way = 'mul'
            else:
                # Compute per-scene local index safely (works for any sid order)
                order = torch.argsort(sid, stable=True)
                sorted_sid = sid[order]
                offsets = torch.cumsum(counts, 0) - counts
                sorted_local = torch.arange(N_K, device=device) - offsets[sorted_sid]
                flat_pos = torch.empty(N_K, dtype=torch.long, device=device)
                flat_pos[order] = sorted_sid * max_n + sorted_local
                padded_centers = obj_center.new_zeros(batch_size * max_n, 3)
                padded_centers[flat_pos] = obj_center.detach()
                padded_centers = padded_centers.view(batch_size, max_n, 3)
                center_dist = padded_centers[:, None, :, :] - padded_centers[:, :, None, :]
                dist = torch.sqrt(center_dist.pow(2).sum(dim=-1, keepdim=True))
                weights = torch.cat([center_dist, dist], dim=-1)  # B max_n max_n 4
                obj_distance_weight = self.self_attn_fc(weights).permute(0, 3, 1, 2)  # B H max_n max_n
                valid_node = torch.arange(max_n, device=device)[None, :] < counts[:, None]  # B max_n
                # Key mask allows attending only to valid nodes in the same scene;
                # give empty scenes / padded queries a safe self-entry so softmax never sees all -inf.
                obj_mask = valid_node[:, None, None, :].expand(batch_size, 1, max_n, max_n).clone()
                empty_scene = counts == 0
                if empty_scene.any():
                    obj_mask[empty_scene, :, :, 0] = True
                attention_matrix_way = 'add'
                batched_self_attn = True
        elif obj_center is not None:
            # get attention weight for object
            batch_size = batch_ids.max().item() + 1
            N_K = obj_feature_3d.shape[0]
            device = obj_feature_3d.device
            obj_mask = torch.zeros(1, 1, N_K, N_K, device=device)
            obj_distance_weight = torch.zeros(1, self.num_heads, N_K, N_K, device=device)
            count = 0

            for i in range(batch_size):

                idx_i = torch.where(batch_ids == i)[0]
                obj_mask[:, :, count:count + len(idx_i), count:count + len(idx_i)] = 1
            
                center_A = obj_center[None, idx_i, :].clone().detach().repeat(len(idx_i), 1, 1)
                center_B = obj_center[idx_i, None, :].clone().detach().repeat(1, len(idx_i), 1)
                center_dist = (center_A - center_B)
                dist = center_dist.pow(2)
                dist = torch.sqrt(torch.sum(dist, dim=-1))[:, :, None]
                weights = torch.cat([center_dist, dist], dim=-1).unsqueeze(0)  # 1 N N 4
                dist_weights = self.self_attn_fc(weights).permute(0,3,1,2)  # 1 num_heads N N
                
                attention_matrix_way = 'add'
                obj_distance_weight[:, :, count:count + len(idx_i), count:count + len(idx_i)] = dist_weights

                count += len(idx_i)

            if edge_active_mask is not None:
                # Restrict the global self-attention to the same local topology
                # visible to message passing. Self loops guarantee every query
                # has at least one finite attention logit.
                topology = torch.eye(
                    N_K, device=device, dtype=torch.bool)
                active_edges = edge_index[:, edge_active_mask.bool()]
                if active_edges.numel():
                    topology[active_edges[0], active_edges[1]] = True
                    topology[active_edges[1], active_edges[0]] = True
                reachability = topology.clone()
                frontier = topology.float()
                for _ in range(max(int(topology_hops) - 1, 0)):
                    frontier = frontier @ topology.float()
                    reachability |= frontier > 0
                obj_mask = obj_mask * reachability[None, None].to(
                    obj_mask.dtype)
        else:
            obj_mask = None
            obj_distance_weight = None
            attention_matrix_way = 'mul'


        for i in range(self.depth):

            if batched_self_attn:
                padded_feat = obj_feature_3d.new_zeros(batch_size * max_n, obj_feature_3d.shape[-1])
                padded_feat[flat_pos] = obj_feature_3d
                padded_feat = padded_feat.view(batch_size, max_n, -1)
                padded_out = self.self_attn[i](
                    padded_feat, padded_feat, padded_feat,
                    attention_weights=obj_distance_weight, way=attention_matrix_way,
                    attention_mask=obj_mask, use_knn=False)
                obj_feature_3d = padded_out.reshape(batch_size * max_n, -1)[flat_pos]
            else:
                obj_feature_3d = obj_feature_3d.unsqueeze(0)
                obj_feature_3d = self.self_attn[i](obj_feature_3d, obj_feature_3d, obj_feature_3d, attention_weights=obj_distance_weight, way=attention_matrix_way, attention_mask=obj_mask, use_knn=False)
                obj_feature_3d = obj_feature_3d.squeeze(0)

            obj_feature_3d, edge_feature_3d = self.gcn_3ds[i](
                obj_feature_3d, edge_feature_3d, edge_index,
                istrain=istrain, edge_active_mask=edge_active_mask)
            
            edge_feature_3d = edge_feature_3d.unsqueeze(0)

            edge_feature_3d = edge_feature_3d.squeeze(0)

            if i < (self.depth-1) or self.depth==1:
                
                obj_feature_3d = F.relu(obj_feature_3d)
                obj_feature_3d = self.drop_out(obj_feature_3d)

                edge_feature_3d = F.relu(edge_feature_3d)
                edge_feature_3d = self.drop_out(edge_feature_3d)

        raw_node = obj_feature_3d
        raw_edge = edge_feature_3d
        self._last_riemannian_stats = {}
        if self.residual_enabled:
            if self.residual_mode == 'spectral_anchor':
                node_groups = batch_ids[:, 0] if batch_ids.ndim > 1 else batch_ids
                obj_feature_3d, node_stats = self._spectral_anchor_transport(
                    residual_node, raw_node, self.node_residual_scale,
                    self.node_residual_max, self.node_residual_norm,
                    group_ids=node_groups, token_mask=object_token_mask)
                self._last_riemannian_stats.update({
                    f'node_{k}': v for k, v in node_stats.items()
                })
                if self.edge_residual_enabled:
                    edge_groups = node_groups[edge_index[0]] if edge_index.numel() else None
                    edge_feature_3d, edge_stats = self._spectral_anchor_transport(
                        residual_edge, raw_edge, self.edge_residual_scale,
                        self.edge_residual_max, self.edge_residual_norm,
                        group_ids=edge_groups, token_mask=edge_token_mask)
                    self._last_riemannian_stats.update({
                        f'edge_{k}': v for k, v in edge_stats.items()
                    })
            elif self.residual_mode == 'riemannian_orthogonal':
                obj_feature_3d, node_stats = self._riemannian_orthogonal_transport(
                    residual_node, raw_node, self.node_residual_scale,
                    self.node_residual_max, self.node_tangent_gate,
                    self.node_residual_norm, token_mask=object_token_mask)
                self._last_riemannian_stats.update({
                    f'node_{k}': v for k, v in node_stats.items()
                })
                if self.edge_residual_enabled:
                    edge_feature_3d, edge_stats = self._riemannian_orthogonal_transport(
                        residual_edge, raw_edge, self.edge_residual_scale,
                        self.edge_residual_max, self.edge_tangent_gate,
                        self.edge_residual_norm, token_mask=edge_token_mask)
                    self._last_riemannian_stats.update({
                        f'edge_{k}': v for k, v in edge_stats.items()
                    })
            else:
                # New configurations can impose modality-specific positive caps;
                # old configurations retain the original tanh parameterization.
                node_scale = self.node_context_scale()
                node_transport = residual_node + node_scale * obj_feature_3d
                # Masked queries must use the learned contextual update rather
                # than a residual dominated by the shared constant mask token.
                # Unmasked inference/export keeps exactly the previous transport.
                if object_token_mask is not None:
                    node_transport = torch.where(
                        object_token_mask[:, None], obj_feature_3d, node_transport)
                obj_feature_3d = self.node_residual_norm(node_transport)
                if self.edge_residual_enabled:
                    edge_transport = (residual_edge
                                      + self.edge_context_scale() * edge_feature_3d)
                    if edge_token_mask is not None:
                        edge_transport = torch.where(
                            edge_token_mask[:, None], edge_feature_3d, edge_transport)
                    edge_feature_3d = self.edge_residual_norm(edge_transport)
                # Otherwise return the unmodified final GNN Edge output:
                # no pre-GNN addition, no alpha scaling, no extra LayerNorm.

        output = (obj_feature_3d, edge_feature_3d)
        if return_raw_node:
            output += (raw_node,)
        if return_raw_edge:
            output += (raw_edge,)
        return output


class MMG_single(torch.nn.Module):

    def __init__(self, dim_node, dim_edge, dim_atten, num_heads=1, aggr= 'max', 
                 use_bn=False,flow='target_to_source', attention = 'fat', 
                 hidden_size=512, depth=1, use_edge:bool=True, **kwargs,
                 ):
        
        super().__init__()

        self.num_heads = num_heads
        self.depth = depth

        self.gcn_3ds = torch.nn.ModuleList()
        
        for _ in range(self.depth):

            self.gcn_3ds.append(GraphEdgeAttenNetwork(
                            num_heads,
                            dim_node,
                            dim_edge,
                            dim_atten,
                            aggr,
                            use_bn=use_bn,
                            flow=flow,
                            attention=attention,
                            use_edge=use_edge,
                            **kwargs))
        
        self.drop_out = torch.nn.Dropout(kwargs['DROP_OUT_ATTEN'])
    
    def forward(self, obj_feature_3d, edge_feature_3d, edge_index, batch_ids, obj_center=None, istrain=False):

        for i in range(self.depth):
            obj_feature_3d, edge_feature_3d = self.gcn_3ds[i](obj_feature_3d, edge_feature_3d, edge_index, istrain=istrain)
            if i < (self.depth-1) or self.depth==1:
                
                obj_feature_3d = F.relu(obj_feature_3d)
                obj_feature_3d = self.drop_out(obj_feature_3d)
                
                edge_feature_3d = F.relu(edge_feature_3d)
                edge_feature_3d = self.drop_out(edge_feature_3d)
        
        return obj_feature_3d, edge_feature_3d

 
class MMG_teacher(torch.nn.Module):

    def __init__(self, dim_node, dim_edge, dim_atten, num_heads=1, aggr= 'max', 
                 use_bn=False,flow='target_to_source', attention = 'fat', 
                 hidden_size=512, depth=1, use_edge:bool=True, **kwargs,
                 ):
        
        super().__init__()

        self.num_heads = num_heads
        self.depth = depth

        self.self_attn_3d = MultiHeadAttention(d_model=dim_node, d_k=dim_node // num_heads, d_v=dim_node // num_heads, h=num_heads)

        self.cross_attn_3d = MultiHeadAttention(d_model=dim_node, d_k=dim_node // num_heads, d_v=dim_node // num_heads, h=num_heads)
        
        self.self_attn_2d = MultiHeadAttention(d_model=dim_node, d_k=dim_node // num_heads, d_v=dim_node // num_heads, h=num_heads)

        self.cross_attn_2d = MultiHeadAttention(d_model=dim_node, d_k=dim_node // num_heads, d_v=dim_node // num_heads, h=num_heads)

        self.fusion_module = nn.Sequential(
            nn.Linear(512 * 4, 512 * 2),
            nn.ReLU(),
            nn.BatchNorm1d(512 * 2),
            nn.Dropout(0.5),
            nn.Linear(512 * 2, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512)
        )

        self.gcns = torch.nn.ModuleList()   
        for _ in range(self.depth):
            
            self.gcns.append(GraphEdgeAttenNetwork(
                            num_heads,
                            dim_node,
                            dim_edge,
                            dim_atten,
                            aggr,
                            use_bn=use_bn,
                            flow=flow,
                            attention=attention,
                            use_edge=use_edge,
                            **kwargs))
           
        self.self_attn_fc = nn.Sequential(  # 4 32 32 4(head)
            nn.Linear(4, 32),  # xyz, dist
            nn.ReLU(),
            nn.LayerNorm(32),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.LayerNorm(32),
            nn.Linear(32, num_heads)
        )
        
        self.drop_out = torch.nn.Dropout(kwargs['DROP_OUT_ATTEN'])
    
    def forward(self, obj_feature_3d, obj_feature_2d, edge_feature, edge_index, batch_ids, obj_center=None, istrain=False):

        if obj_center is not None:
            # get attention weight
            batch_size = batch_ids.max().item() + 1
            N_K = obj_feature_3d.shape[0]
            mask = torch.zeros(1, 1, N_K, N_K).cuda()
            distance = torch.zeros(1, self.num_heads, N_K, N_K).cuda()
            count = 0

            for i in range(batch_size):

                idx_i = torch.where(batch_ids == i)[0]
                mask[:, :, count:count + len(idx_i), count:count + len(idx_i)] = 1
            
                center_A = obj_center[None, idx_i, :].clone().detach().repeat(len(idx_i), 1, 1)
                center_B = obj_center[idx_i, None, :].clone().detach().repeat(1, len(idx_i), 1)
                center_dist = (center_A - center_B)
                dist = center_dist.pow(2)
                dist = torch.sqrt(torch.sum(dist, dim=-1))[:, :, None]
                weights = torch.cat([center_dist, dist], dim=-1).unsqueeze(0)  # 1 N N 4
                dist_weights = self.self_attn_fc(weights).permute(0,3,1,2)  # 1 num_heads N N
                
                attention_matrix_way = 'add'
                distance[:, :, count:count + len(idx_i), count:count + len(idx_i)] = dist_weights

                count += len(idx_i)
        else:
            mask = None
            distance = None
            attention_matrix_way = 'mul'
         
        obj_feature_3d = obj_feature_3d.unsqueeze(0)
        obj_feature_2d = obj_feature_2d.unsqueeze(0)
        
        obj_feature_3d_sa = self.self_attn_3d(obj_feature_3d, obj_feature_3d, obj_feature_3d, attention_weights=distance, way=attention_matrix_way, attention_mask=mask)
        obj_feature_2d_sa = self.self_attn_2d(obj_feature_2d, obj_feature_2d, obj_feature_2d, attention_weights=distance, way=attention_matrix_way, attention_mask=mask)
        obj_feature_3d_ca = self.cross_attn_3d(obj_feature_3d_sa, obj_feature_2d_sa, obj_feature_2d_sa, attention_weights=distance, way=attention_matrix_way, attention_mask=mask)
        obj_feature_2d_ca = self.cross_attn_2d(obj_feature_2d_sa, obj_feature_3d_sa, obj_feature_3d_sa, attention_weights=distance, way=attention_matrix_way, attention_mask=mask)
        
        obj_feature_3d_sa = obj_feature_3d_sa.squeeze(0)
        obj_feature_2d_sa = obj_feature_2d_sa.squeeze(0)
        obj_feature_3d_ca = obj_feature_3d_ca.squeeze(0)
        obj_feature_2d_ca = obj_feature_2d_ca.squeeze(0)
        
        # fusion 3d and 2d
        obj_feature = self.fusion_module(torch.cat([obj_feature_3d_sa, obj_feature_2d_sa, obj_feature_3d_ca, obj_feature_2d_ca], dim=-1))
        obj_feature_mimic = obj_feature.clone().detach()
        
        for i in range(self.depth):

            obj_feature, edge_feature = self.gcns[i](obj_feature, edge_feature, edge_index, istrain=istrain)

            if i < (self.depth-1) or self.depth==1:
                
                obj_feature = F.relu(obj_feature)
                obj_feature = self.drop_out(obj_feature)
                
                edge_feature = F.relu(edge_feature)
                edge_feature = self.drop_out(edge_feature)
        
        return obj_feature, edge_feature, obj_feature_mimic


class MMG_student(torch.nn.Module):

    def __init__(self, dim_node, dim_edge, dim_atten, num_heads=1, aggr= 'max', 
                 use_bn=False,flow='target_to_source', attention = 'fat', 
                 hidden_size=512, depth=1, use_edge:bool=True, **kwargs,
                 ):
        
        super().__init__()

        self.num_heads = num_heads
        self.depth = depth

        self.self_attn_before = MultiHeadAttention(d_model=dim_node, d_k=dim_node // num_heads, d_v=dim_node // num_heads, h=num_heads)
        self.self_attn_after = MultiHeadAttention(d_model=dim_node, d_k=dim_node // num_heads, d_v=dim_node // num_heads, h=num_heads)
        self.gcns = torch.nn.ModuleList()
        
        for _ in range(self.depth):
            
            self.gcns.append(GraphEdgeAttenNetwork(
                            num_heads,
                            dim_node,
                            dim_edge,
                            dim_atten,
                            aggr,
                            use_bn=use_bn,
                            flow=flow,
                            attention=attention,
                            use_edge=use_edge,
                            **kwargs))
           
        self.self_attn_fc = nn.Sequential(  # 4 32 32 4(head)
            nn.Linear(4, 32),  # xyz, dist
            nn.ReLU(),
            nn.LayerNorm(32),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.LayerNorm(32),
            nn.Linear(32, num_heads)
        )

        self.modality_learner = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(256),
            nn.BatchNorm1d(256),
            nn.Linear(256, 512)
        )

        self.mlp = nn.Linear(512 * 2, 512)
        
        self.drop_out = torch.nn.Dropout(kwargs['DROP_OUT_ATTEN'])
    
    def forward(self, obj_feature, edge_feature, edge_index, batch_ids, obj_center=None, istrain=False):
        
        if obj_center is not None:
            # get attention weight
            batch_size = batch_ids.max().item() + 1
            N_K = obj_feature.shape[0]
            mask = torch.zeros(1, 1, N_K, N_K).cuda()
            distance = torch.zeros(1, self.num_heads, N_K, N_K).cuda()
            count = 0

            for i in range(batch_size):

                idx_i = torch.where(batch_ids == i)[0]
                mask[:, :, count:count + len(idx_i), count:count + len(idx_i)] = 1
            
                center_A = obj_center[None, idx_i, :].clone().detach().repeat(len(idx_i), 1, 1)
                center_B = obj_center[idx_i, None, :].clone().detach().repeat(1, len(idx_i), 1)
                center_dist = (center_A - center_B)
                dist = center_dist.pow(2)
                dist = torch.sqrt(torch.sum(dist, dim=-1))[:, :, None]
                weights = torch.cat([center_dist, dist], dim=-1).unsqueeze(0)  # 1 N N 4
                dist_weights = self.self_attn_fc(weights).permute(0,3,1,2)  # 1 num_heads N N
                
                attention_matrix_way = 'add'
                distance[:, :, count:count + len(idx_i), count:count + len(idx_i)] = dist_weights

                count += len(idx_i)
        else:
            mask = None
            distance = None
            attention_matrix_way = 'mul'
 
        
        obj_feature = obj_feature.unsqueeze(0)
        obj_feature = self.self_attn_before(obj_feature, obj_feature, obj_feature, attention_weights=distance, way=attention_matrix_way, attention_mask=mask)
        obj_feature = obj_feature.squeeze(0)

        #obj_feature_tmp = obj_feature.clone()
        #obj_feature_mimic = self.modality_learner(obj_feature)
        obj_feature_mimic = obj_feature.clone()
        # obj_feature_tmp = torch.cat([obj_feature_tmp, obj_feature_mimic.detach()], dim=-1)
        # obj_feature = self.mlp(obj_feature_tmp)
        
        obj_feature = obj_feature.unsqueeze(0)
        obj_feature = self.self_attn_after(obj_feature, obj_feature, obj_feature, attention_weights=distance, way=attention_matrix_way, attention_mask=mask)
        obj_feature = obj_feature.squeeze(0)
        
        for i in range(self.depth):

            obj_feature, edge_feature = self.gcns[i](obj_feature, edge_feature, edge_index, istrain=istrain)

            if i < (self.depth-1) or self.depth==1:
                
                obj_feature = F.relu(obj_feature)
                obj_feature = self.drop_out(obj_feature)
                
                edge_feature = F.relu(edge_feature)
                edge_feature = self.drop_out(edge_feature)
        
        return obj_feature, edge_feature, obj_feature_mimic
