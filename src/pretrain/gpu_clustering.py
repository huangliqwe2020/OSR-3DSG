"""CUDA MiniBatch K-Means for online probes, without optional dependencies.

Follows sklearn 1.7 MiniBatchKMeans: greedy k-means++ candidates, validation
selection, replacement minibatches, count-weighted updates, low-count
reassignment, and exponentially smoothed inertia stopping. Floating-point
reduction order differs, so assignments need not match sklearn bit for bit.
"""
import math
from contextlib import contextmanager

import numpy as np
import torch


@contextmanager
def precise_cuda_math(device):
    # Probe distances are sensitive when nearly collinear embeddings differ.
    # Restore global flags before the next training batch.
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast(device_type=torch.device(device).type, enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def _distances(x, centers):
    distances = x.square().sum(1,keepdim=True) + centers.square().sum(1)[None]
    return (distances - 2. * (x @ centers.T)).clamp_min_(0.)


def _assign(x, centers, chunk_size=8192):
    labels, inertia = [], x.new_zeros(())
    for block in x.split(chunk_size):
        distance = _distances(block,centers)
        values, indices = distance.min(1)
        labels.append(indices)
        inertia += values.sum()
    return torch.cat(labels), inertia


def _greedy_plus_plus(x, clusters, rng):
    # sklearn upcasts FP32 distances in k-means++ too. Double precision avoids
    # cancellation in the normalized, highly correlated probe embeddings.
    work = x.double()
    first = int(rng.choice(len(x),p=np.full(len(x),1./len(x))))
    centers = [x[first]]
    closest = _distances(work,work[first:first+1]).flatten()
    trials = 2 + int(np.log(clusters))
    for _ in range(1,clusters):
        potential = float(closest.sum())
        thresholds = torch.as_tensor(rng.uniform(size=trials)*potential,
                                     device=x.device,dtype=torch.float64)
        candidates = torch.searchsorted(closest.cumsum(0),thresholds).clamp_max_(len(x)-1)
        costs = torch.minimum(_distances(work,work[candidates]).T,closest[None])
        best = int(costs.sum(1).argmin())
        closest = costs[best]
        centers.append(x[candidates[best]])
    return torch.stack(centers)


@torch.no_grad()
def minibatch_kmeans(features, n_clusters, seed=2020, n_init=10, max_iter=200,
                     batch_size=4096, reassignment_ratio=.01,
                     max_no_improvement=10, device='cuda'):
    """Return CPU assignments and transparent algorithm/device metadata."""
    if not isinstance(n_clusters,int) or n_clusters < 1:
        raise ValueError('n_clusters must be a positive integer')
    x = torch.as_tensor(features,dtype=torch.float32,device=device).contiguous()
    if x.ndim!=2 or len(x)<n_clusters or x.shape[1]<1:
        raise ValueError('Expected at least n_clusters finite feature rows')
    if not torch.isfinite(x).all():
        raise ValueError('Cluster features must be finite')
    if min(n_init,max_iter,batch_size)<1 or not 0<=reassignment_ratio<1:
        raise ValueError('Invalid MiniBatchKMeans configuration')
    rng = np.random.RandomState(seed)
    n, batch_size = len(x), min(batch_size,len(x))
    init_size = min(n,max(3*batch_size,3*n_clusters))
    with precise_cuda_math(x.device):
        validation = x[torch.as_tensor(rng.randint(0,n,init_size),device=x.device)]
        best_centers, best_cost = None, math.inf
        for _ in range(n_init):
            if init_size < n:
                subset = x[torch.as_tensor(rng.randint(0,n,init_size),device=x.device)]
            else:
                subset = x
            centers = _greedy_plus_plus(subset,n_clusters,rng)
            _, cost = _assign(validation.double(),centers.double())
            if float(cost)<best_cost:
                best_centers,best_cost = centers.clone(),float(cost)
        centers = best_centers
        counts = torch.zeros(n_clusters,device=x.device)
        since_reassign = no_improvement = 0
        ewa = ewa_min = None
        for step in range(max_iter*n//batch_size):
            indices = torch.as_tensor(rng.randint(0,n,batch_size),device=x.device)
            batch = x[indices]
            since_reassign += batch_size
            reassign = bool((counts==0).any()) or since_reassign>=10*n_clusters
            if reassign:
                since_reassign = 0
            labels, _ = _assign(batch,centers)
            # Direct distances for inertia, avoiding subtractive cancellation.
            inertia = float((batch-centers[labels]).square().sum())/batch_size
            membership = torch.nn.functional.one_hot(labels,n_clusters).to(x.dtype)
            new_counts = membership.sum(0)
            sums = membership.T @ batch
            total = counts + new_counts
            updated = (centers*counts[:,None]+sums)/total.clamp_min(1.)[:,None]
            centers = torch.where((new_counts>0)[:,None],updated,centers)
            counts = total
            if reassign and reassignment_ratio>0:
                replace = counts < reassignment_ratio*counts.max()
                if int(replace.sum()) > .5*batch_size:
                    replace[counts.argsort()[int(.5*batch_size):]] = False
                number = int(replace.sum())
                if number:
                    samples = torch.as_tensor(
                        rng.choice(batch_size,replace=False,size=number),device=x.device)
                    centers[replace] = batch[samples]
                    counts[replace] = counts[~replace].min()
            if step==0:
                continue
            alpha = min(2.*batch_size/(n+1),1.)
            ewa = inertia if ewa is None else (1-alpha)*ewa+alpha*inertia
            if ewa_min is None or ewa<ewa_min:
                ewa_min,no_improvement = ewa,0
            else:
                no_improvement += 1
            if max_no_improvement is not None and no_improvement>=max_no_improvement:
                break
        labels, _ = _assign(x,centers)
        inertia = float((x-centers[labels]).square().sum())
    return labels.cpu().numpy(), dict(
        clustering_backend='torch_cuda' if x.is_cuda else 'torch_cpu_test',
        clustering_algorithm='minibatch_kmeans', clustering_device=str(x.device),
        clustering_dtype='float32', initialization_distance_dtype='float64',
        n_init=n_init, max_iter=max_iter, batch_size=batch_size,
        reassignment_ratio=reassignment_ratio, max_no_improvement=max_no_improvement,
        n_steps=step+1, inertia=inertia)


@torch.no_grad()
def feature_health_cuda(features, device='cuda'):
    """Same float64 covariance/eigenvalue health definitions as the CPU probe."""
    with precise_cuda_math(device):
        x = torch.as_tensor(features,dtype=torch.float64,device=device)
        # Match sklearn.normalize's zero/near-zero norm protection.
        norm = torch.linalg.vector_norm(x,dim=1,keepdim=True)
        norm = torch.where(norm<10*torch.finfo(x.dtype).eps,torch.ones_like(norm),norm)
        x = x/norm
        centered = x-x.mean(0,keepdim=True)
        covariance = centered.T@centered/max(len(x)-1,1)
        eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min_(0.)
        mass = eigenvalues.sum()
        if float(mass)>0:
            probabilities = eigenvalues/mass
            effective_rank = float((-(probabilities*(probabilities+1e-12).log()).sum()).exp())
        else:
            effective_rank = 0.
        summed = x.sum(0)
        mean_cosine = float((summed@summed-len(x))/(len(x)*(len(x)-1))) if len(x)>1 else 1.
        return dict(mean_dimension_std=float(centered.std(0,unbiased=False).mean()),
            effective_rank=effective_rank,
            effective_rank_ratio=effective_rank/max(min(len(x)-1,x.shape[1]),1),
            mean_pairwise_cosine=mean_cosine)
