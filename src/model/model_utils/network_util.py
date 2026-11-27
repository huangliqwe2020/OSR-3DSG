#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct 10 16:46:24 2020

@author: sc
"""

import torch
from src.model.model_utils.networks_base import mySequential

def MLP(channels: list, do_bn=False, on_last=False, drop_out=None):
    """ Multi-layer perceptron """
    n = len(channels)
    layers = []
    offset = 0 if on_last else 1
    for i in range(1, n):
        layers.append(
            torch.nn.Conv1d(channels[i - 1], channels[i], kernel_size=1, bias=True))
        if i < (n-offset):
            if do_bn:
                layers.append(torch.nn.BatchNorm1d(channels[i]))
            layers.append(torch.nn.ReLU())
            
            if drop_out is not None:
                layers.append(torch.nn.Dropout(drop_out))
    return mySequential(*layers)


def build_mlp(dim_list, activation='relu', do_bn=False,
              dropout=0, on_last=False):
   layers = []
   for i in range(len(dim_list) - 1):
     dim_in, dim_out = dim_list[i], dim_list[i + 1]
     layers.append(torch.nn.Linear(dim_in, dim_out))
     final_layer = (i == len(dim_list) - 2)
     if not final_layer or on_last:
       if do_bn:
         layers.append(torch.nn.BatchNorm1d(dim_out))
       if activation == 'relu':
         layers.append(torch.nn.ReLU())
       elif activation == 'leakyrelu':
         layers.append(torch.nn.LeakyReLU())
     if dropout > 0:
       layers.append(torch.nn.Dropout(p=dropout))
   return torch.nn.Sequential(*layers)


class Gen_Index(torch.nn.Module):
    """ A sequence of scene graph convolution layers  """
    def __init__(self,flow="target_to_source"):
        super().__init__()
        self.flow = flow
        
    def forward(self, x, edges_indices):
        if self.flow == "target_to_source":
            x_i = x[edges_indices[0]]
            x_j = x[edges_indices[1]]
        else:
            x_i = x[edges_indices[1]]
            x_j = x[edges_indices[0]]
        return x_i, x_j

    def message(self, x_i, x_j):
        return x_i,x_j

class Aggre_Index(torch.nn.Module):
    def __init__(self,aggr='add', node_dim=-2,flow="source_to_target"):
        super().__init__()
        self.aggr = aggr
        self.flow = flow

    def forward(self, x, edge_index,dim_size):
        index = edge_index[0] if self.flow == "target_to_source" else edge_index[1]
        out_shape = (dim_size,) + tuple(x.shape[1:])
        if self.aggr in ["add", "sum", "mean"]:
            out = x.new_zeros(out_shape)
            out.index_add_(0, index, x)
            if self.aggr == "mean":
                count = x.new_zeros(dim_size)
                count.index_add_(0, index, torch.ones_like(index, dtype=x.dtype))
                out = out / count.clamp_min(1).view(-1, *([1] * (x.ndim - 1)))
            return out

        if self.aggr == "max":
            out = x.new_full(out_shape, -torch.inf)
            expand_index = index.view(-1, *([1] * (x.ndim - 1))).expand_as(x)
            if hasattr(out, "scatter_reduce_"):
                out.scatter_reduce_(0, expand_index, x, reduce="amax", include_self=True)
            else:
                for edge_id in range(x.shape[0]):
                    out[index[edge_id]] = torch.maximum(out[index[edge_id]], x[edge_id])
            return torch.where(torch.isinf(out), torch.zeros_like(out), out)

        raise NotImplementedError("unknown aggregation: {}".format(self.aggr))

