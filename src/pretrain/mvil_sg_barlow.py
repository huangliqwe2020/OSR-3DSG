"""MVIL-SG's Barlow projector and summed redundancy-reduction objective.

Matches SGG_pretraining/src/model/{SGFN_MMG/model.py,BT_with_CRR.py}.
Only degenerate batches/stds receive guards to avoid NaNs or BatchNorm errors.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MVILSGBarlowProjector(nn.Module):
    def __init__(self, in_dim, out_dim=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024), nn.BatchNorm1d(1024), nn.ReLU(),
            nn.Linear(1024, out_dim), nn.BatchNorm1d(out_dim))

    def forward(self, features):
        if self.training and features.shape[0] < 2:
            # A singleton has no Barlow correlation objective. Still allow
            # inference/probes without modifying the BN running statistics.
            for layer in self.net:
                if isinstance(layer, nn.BatchNorm1d):
                    features = F.batch_norm(
                        features, layer.running_mean, layer.running_var,
                        layer.weight, layer.bias, training=False, eps=layer.eps)
                else:
                    features = layer(features)
            return features
        return self.net(features)


def mvil_sg_barlow_twins_loss(view_a, view_b, redundancy_lambda=0.0053):
    if view_a.shape != view_b.shape or view_a.ndim != 2:
        raise ValueError('Barlow views must have identical [samples, features] shapes')
    if view_a.shape[0] < 2:
        zero = (view_a.sum() + view_b.sum()) * 0.0
        return zero, zero.detach(), zero.detach()
    # MVIL-SG uses torch.std's sample standard deviation (correction=1).
    a = (view_a - view_a.mean(0)) / view_a.std(0).clamp_min(1e-4)
    b = (view_b - view_b.mean(0)) / view_b.std(0).clamp_min(1e-4)
    correlation = a.T @ b / view_a.shape[0]
    diagonal = (torch.diagonal(correlation) - 1.0).square().sum()
    dim = correlation.shape[0]
    off_diagonal = correlation.flatten()[:-1].view(dim - 1, dim + 1)[:, 1:]
    redundancy = off_diagonal.square().sum()
    return diagonal + redundancy_lambda * redundancy, diagonal, redundancy
