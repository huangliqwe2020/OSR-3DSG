"""Geometry-only ScanNet/ScanNet++ subgraphs admitted by explicit offline audits."""
import copy
import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, ConcatDataset

from src.utils.op_utils import gen_descriptor


class AuditedScanNetPP(Dataset):
    def __init__(self, manifest, num_points=1024, num_rel_classes=26,
                 max_edges=256, cache_scenes=4, dataset='scannetpp'):
        self.manifest_path = Path(manifest).resolve()
        content = self.manifest_path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(content).hexdigest()
        audit = json.loads(content)
        if audit.get('schema_version') != 1:
            raise ValueError('Unsupported auxiliary dataset audit schema')
        if dataset not in ('scannetpp', 'scannet') or audit.get('dataset_id', 'scannetpp') != dataset:
            raise ValueError('Audit manifest dataset differs from requested source')
        self.dataset = dataset
        self.root = Path(audit['root'])
        self.graphs = [g for row in audit['scenes'] if row['accepted']
                       for g in row['subgraphs']]
        self.source_files = {row['scene_id']: row['source_files']
                             for row in audit['scenes'] if row['accepted']}
        if not self.graphs or len(self.graphs) != audit['accepted_subgraphs']:
            raise ValueError('Empty or inconsistent audited graph list')
        pattern = '[0-9a-f]{10}' if dataset == 'scannetpp' else r'scene\d{4}_\d{2}'
        if any(not re.fullmatch(pattern, g['scene_id']) for g in self.graphs):
            raise ValueError('Only original scenes of the requested dataset may enter this source')
        self.num_points = int(num_points)
        self.num_rel_classes = int(num_rel_classes)
        self.max_edges = int(max_edges)
        self.cache_scenes = int(cache_scenes)
        self._cache = OrderedDict()

    def __len__(self):
        return len(self.graphs)

    def _scene(self, sid):
        if sid not in self._cache:
            path = self.root / sid / 'sensorsData'
            for name, expected in self.source_files[sid].items():
                stat = (path/name).stat()
                if stat.st_size != expected['size'] or stat.st_mtime_ns != expected['mtime_ns']:
                    raise RuntimeError('Audited source changed: '+str(path/name))
            points = np.load(path / 'points.npy', allow_pickle=False)
            ids = np.load(path / 'instance.npy', allow_pickle=False)
            # Pre-index once per cached scene; no GT or text labels loaded.
            self._cache[sid] = {int(key): points[ids == key].copy()
                                for key in np.unique(ids) if key > 0}
            while len(self._cache) > self.cache_scenes:
                self._cache.popitem(last=False)
        self._cache.move_to_end(sid)
        return self._cache[sid]

    def __getitem__(self, index):
        graph = self.graphs[index]
        clouds = self._scene(graph['scene_id'])
        nodes = list(graph['nodes'])
        np.random.shuffle(nodes)
        mapping = {key: i for i, key in enumerate(nodes)}
        obj = torch.empty(len(nodes), self.num_points, 3)
        desc = torch.empty(len(nodes), 11)
        for i, key in enumerate(nodes):
            cloud = clouds[key]
            # Match the existing 3DSSG loader: metric coordinates, random
            # sampling with replacement, centroid subtraction without scaling.
            chosen = np.random.choice(len(cloud), self.num_points, replace=True)
            sample = torch.from_numpy(cloud[chosen].astype(np.float32))
            desc[i] = gen_descriptor(sample)
            obj[i] = sample - sample.mean(0)
        edges = np.asarray([[mapping[s], mapping[d]] for s, d in graph['edges']], dtype=np.int64)
        # Random paired edge cap: never retain a reverse edge after hiding its
        # partner, and never use GT to choose edges.
        if self.max_edges > 0 and len(edges) > self.max_edges:
            groups = {}
            for edge in edges.tolist():
                groups.setdefault(tuple(sorted(edge)), []).append(edge)
            keys = list(groups)
            np.random.shuffle(keys)
            selected = []
            for key in keys:
                if len(selected) + len(groups[key]) <= self.max_edges:
                    selected.extend(groups[key])
            edges = np.asarray(selected, dtype=np.int64)
        # Placeholders satisfy the common collator. The pretrain loop discards
        # both targets; no ScanNet++ class mapping or synthetic semantic GT.
        return (obj, torch.empty(0), torch.full((len(nodes),), -1, dtype=torch.long),
                torch.zeros(len(edges), self.num_rel_classes),
                torch.from_numpy(edges), desc,
                f"{self.dataset}::{graph['scene_id']}::{graph['graph_index']}")


def dataset_source_specs(options):
    if not options or not options.get('enabled', False):
        return []
    sources = options.get('sources')
    if sources is None:
        sources = [dict(dataset='scannetpp', audit_manifest=options['audit_manifest'],
                        audit_manifest_sha256=options.get('audit_manifest_sha256'),
                        max_edges=options.get('max_edges', 256))]
    result = [dict(dataset=s['dataset'], audit_manifest=str(Path(s['audit_manifest']).resolve()),
                   audit_manifest_sha256=s.get('audit_manifest_sha256'),
                   max_edges=s.get('max_edges', options.get('max_edges', 256))) for s in sources]
    names = [s['dataset'] for s in result]
    if len(set(names)) != len(names) or any(n not in ('scannetpp', 'scannet') for n in names):
        raise ValueError('Duplicate or unsupported auxiliary dataset sources')
    return result


def mixed_pretrain_dataset(ssg, options, num_points, num_rel_classes, ssg_validation=None):
    if not options or not options.get('enabled', False):
        return ssg, None
    if options.get('sampling', 'concat_shuffle') != 'concat_shuffle':
        raise ValueError('Only explicit concat_shuffle mixed sampling is supported')
    datasets, source_info = [ssg], []
    include_validation = bool(options.get('include_3dssg_validation', False))
    if include_validation:
        if ssg_validation is None:
            raise ValueError('Full 3DSSG pretraining requires its validation dataset')
        if set(ssg.scans) & set(ssg_validation.scans):
            raise ValueError('Duplicate graph IDs between 3DSSG training and validation')
        # Keep the evaluation instance untouched; its graph inventory is reused
        # with the same training sampling and edge policy as the training split.
        extra_ssg = copy.copy(ssg_validation)
        for key in ('for_train', 'shuffle_objs', 'max_edges',
                    'require_positive_relation', 'preserve_positive_edges', 'use_data_augmentation'):
            setattr(extra_ssg, key, getattr(ssg, key))
        datasets.append(extra_ssg)
    for spec in dataset_source_specs(options):
        manifest = Path(spec['audit_manifest'])
        actual = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if not spec['audit_manifest_sha256'] or spec['audit_manifest_sha256'] != actual:
            raise ValueError('Missing or changed auxiliary audit manifest SHA256')
        extra = AuditedScanNetPP(manifest, num_points, num_rel_classes,
                                max_edges=spec['max_edges'], dataset=spec['dataset'])
        datasets.append(extra)
        source_info.append(dict(**spec, graphs=len(extra)))
    info = dict(sampling='concat_shuffle: each subgraph once per epoch',
                ssg_graphs=len(ssg) + (len(ssg_validation) if include_validation else 0), sources=source_info,
                total_graphs=sum(len(d) for d in datasets),
                semantic_labels_used=False, offline_augmented_scenes=False,
                validation='unchanged 3DSSG validation only')
    if include_validation:
        info.update(ssg_train_graphs=len(ssg), ssg_validation_graphs=len(ssg_validation),
                    validation='3DSSG validation graphs included in pretraining; in-sample monitoring',
                    evaluation_overlaps_pretraining=True)
    for source in source_info:
        info[source['dataset']+'_graphs'] = source['graphs']
    if len(source_info) == 1:
        info.update(audit_manifest=source_info[0]['audit_manifest'],
                    audit_manifest_sha256=source_info[0]['audit_manifest_sha256'])
    return ConcatDataset(datasets), info
