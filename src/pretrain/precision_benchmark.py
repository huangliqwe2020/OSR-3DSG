"""A/B benchmark on cached real graphs; never writes training checkpoints."""
import copy
import gc
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import torch

from src.pretrain.precision import training_autocast, validate_precision
from src.pretrain.shared_topology import shared_topology_indices
from src.pretrain.training_schedule import (
    learning_rate_scale, scheduled_barlow_weights, scheduled_dino_edge_hard_fraction)


def benchmark_precision(pre, opt, loader, wrapper, config, epoch, run_dir,
                        accum_steps, point_masker):
    from tools.pretrain_ctarm_ibot import (
        make_batched_view, object_identity_keys, resolve_view_specs, seed_all)
    validate_precision('bf16', 'cuda')
    aug, train, obj_cfg = config['augmentation'], config['training'], config['objectives']
    if aug['student_mask_strategy'] != 'fps_groups':
        raise ValueError('This benchmark mirrors the active fps_groups configuration')
    cached = []
    for items in loader:
        cached.append(items)
        if len(cached) == 2 * accum_steps:
            break
    if len(cached) != 2 * accum_steps:
        raise ValueError('Benchmark needs two full accumulated updates')
    sources = Counter()
    shapes = []
    for items in cached:
        processed = wrapper.data_processing_val(items)
        points, _, _, edges, _, _, scans = processed
        shapes.append(dict(objects=len(points), edges=len(edges), scenes=len(scans)))
        for scan in scans:
            sources[str(scan).split('::')[0] if '::' in str(scan) else '3dssg'] += 1
        del processed, points, edges
    crops, view_points, teacher_points = resolve_view_specs(aug, wrapper.config.dataset.num_points)
    weights = scheduled_barlow_weights(epoch, train.get('dino_schedule'), obj_cfg['loss_weights'])
    total_epochs = train['scheduler_total_epochs']
    for group in opt.param_groups:
        group['lr'] = train['lr'] * group.get('lr_multiplier', 1.) * learning_rate_scale(
            epoch, total_epochs, train['lr_warmup_epochs'])
    pre.set_dino_edge_hard_fraction(scheduled_dino_edge_hard_fraction(
        epoch, train['dino_edge_curriculum']))
    pre.set_teacher_temperature(obj_cfg['teacher_temperature_start'])
    momentum = obj_cfg['teacher_momentum_start']
    initial = {k: v.detach().cpu().clone() for k, v in pre.state_dict().items()}
    initial_opt = copy.deepcopy(opt.state_dict())
    parameters = [p for p in pre.parameters() if p.requires_grad]
    records, checks = [], {}

    def reset():
        opt.zero_grad(set_to_none=True)
        pre.load_state_dict(initial)
        opt.load_state_dict(copy.deepcopy(initial_opt))
        pre.train()
        gc.collect()
        torch.cuda.empty_cache()
        seed_all(8301)

    def forward(index, precision):
        # Same graph, view, and mask seeds for every precision and repeat.
        seed_all(9100 + index % len(cached))
        points, _, _, edges, desc, batch, scans = wrapper.data_processing_val(
            cached[index % len(cached)])
        keys, uids = object_identity_keys(scans, batch)
        topo = aug['shared_topology']
        kept, _, shared_edges = shared_topology_indices(
            edges.T.contiguous().long(), batch, **{k:v for k,v in topo.items() if k!='enabled'})
        points, desc, batch, keys, uids = (
            points[kept], desc[kept], batch[kept], keys[kept], uids[kept])
        edges = shared_edges
        groups = batch[:,0].long().unique(sorted=True)
        angles = torch.zeros(len(groups), device=points.device)
        scales = torch.ones(len(groups), device=points.device)
        views = [make_batched_view(points, desc, batch, angles,
                     point_drop=aug['student_point_drop'], jitter_std=aug['student_jitter_std'],
                     scene_scales=scales, local_crop_ratio=crops[v], point_masker=point_masker,
                     output_num_points=view_points[v], return_point_offsets=True) for v in (0,1)]
        teacher, teacher_desc, teacher_offset = make_batched_view(
            points, desc, batch, angles, scene_scales=scales,
            local_crop_ratio=aug['teacher_local_crop_ratio'],
            output_num_points=teacher_points, return_point_offsets=True)
        edge_angles = angles[batch[edges[0],0].long()]
        with training_autocast(precision):
            return pre.loss_views(
                views[0][0], views[1][0], edge_angles, edge_angles, edges,
                views[0][1], views[1][1], batch,
                teacher_view1=teacher, teacher_view2=teacher,
                teacher_descriptor1=teacher_desc, teacher_descriptor2=teacher_desc,
                student_point_offsets1=views[0][2], student_point_offsets2=views[1][2],
                teacher_point_offsets1=teacher_offset, teacher_point_offsets2=teacher_offset,
                object_scene_keys=keys, object_uids=uids, weights=weights)

    # Single-batch numeric comparison from identical parameters, before timing.
    gradient_samples = {}
    for precision in ('fp32','bf16'):
        reset()
        dtypes = Counter()
        handles = []
        def observe(module, inputs, output):
            if torch.is_tensor(output):
                dtypes[str(output.dtype)] += 1
        for module in pre.modules():
            if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
                handles.append(module.register_forward_hook(observe))
        loss, logs = forward(0, precision)
        loss.backward()
        for handle in handles:
            handle.remove()
        assert all(p.dtype==torch.float32 for p in pre.parameters())
        assert all(torch.isfinite(p.grad).all() for p in parameters if p.grad is not None)
        gradient_samples[precision] = torch.cat([
            p.grad.detach().flatten()[:1024].float().cpu()
            for p in parameters if p.grad is not None])
        checks[precision] = dict(
            loss=float(loss.detach()), loss_dtype=str(loss.dtype),
            linear_conv_output_dtypes=dict(dtypes),
            center_dtype=str(logs['_center_edge'].dtype),
            dino_relation=float(logs['edge_invariant']),
            jepa_relation=float(logs['edge_latent_prediction']),
            all_parameters_fp32=True, finite_gradients=True)
        print('precision_numeric_check', json.dumps({precision:checks[precision]}), flush=True)
        del loss, logs
    checks['sampled_gradient_cosine'] = float(torch.nn.functional.cosine_similarity(
        gradient_samples['fp32'],gradient_samples['bf16'],dim=0))
    checks['loss_relative_difference'] = abs(checks['bf16']['loss']-checks['fp32']['loss']) / max(
        abs(checks['fp32']['loss']),1e-8)
    if checks['bf16']['linear_conv_output_dtypes'].get('torch.bfloat16',0)==0:
        raise RuntimeError('BF16 did not actually execute Linear/Conv layers')
    del gradient_samples

    for repeat, precision in enumerate(('fp32','bf16','bf16','fp32')):
        reset()
        times, losses = [], []
        for update in range(6):  # Two warmup + four measured accumulated updates.
            if update==2:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            centers = []
            opt.zero_grad(set_to_none=True)
            for micro in range(accum_steps):
                loss, logs = forward(update*accum_steps+micro,precision)
                (loss/accum_steps).backward()
                centers.append(tuple(logs[k].detach() for k in (
                    '_center_edge','_center_object','_center_triplet','_center_object_semantic')))
                last_loss = loss.detach()
                del loss, logs
            norm = torch.nn.utils.clip_grad_norm_(parameters,5.)
            opt.step()
            pre.update_teacher(momentum)
            pre.update_center(*(torch.cat([c[i] for c in centers]) for i in range(4)))
            del centers
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-started
            if not torch.isfinite(norm) or not torch.isfinite(last_loss):
                raise RuntimeError('Non-finite benchmark loss or gradient')
            if update>=2:
                times.append(elapsed)
                losses.append(float(last_loss))
        record = dict(precision=precision,repeat=repeat,
            seconds_per_optimizer_update=times, losses=losses,
            median_seconds=statistics.median(times),
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        records.append(record)
        print('precision_benchmark_round',json.dumps(record),flush=True)
    summary = {}
    for precision in ('fp32','bf16'):
        selected = [r for r in records if r['precision']==precision]
        times = [t for r in selected for t in r['seconds_per_optimizer_update']]
        median = statistics.median(times)
        summary[precision] = dict(seconds_per_update=median,
            scenes_per_second=train['batch_size']*accum_steps/median,
            peak_allocated_gib=max(r['peak_allocated_gib'] for r in selected),
            peak_reserved_gib=max(r['peak_reserved_gib'] for r in selected))
    summary['speedup'] = summary['fp32']['seconds_per_update']/summary['bf16']['seconds_per_update']
    result = dict(device=torch.cuda.get_device_name(),torch_version=torch.__version__,
        batch_size=train['batch_size'],accum_steps=accum_steps,
        warmup_updates=2,measured_updates_per_round=4,order=['fp32','bf16','bf16','fp32'],
        input_sources=dict(sources),cached_batch_shapes=shapes,checks=checks,
        scope='cached real batches: transfer, shared topology, point views, forward, backward, AdamW, EMA, DINO centers; excludes disk loading, probe, checkpoints',
        summary=summary,rounds=records)
    Path(run_dir,'precision_benchmark.json').write_text(json.dumps(result,indent=2)+'\n')
    print('precision_benchmark_result',json.dumps(result),flush=True)
