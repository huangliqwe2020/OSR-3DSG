
import os
import torch
from torch.utils.tensorboard import SummaryWriter

from src.dataset.dataset_builder import build_dataset
from src.model.SGFN_MMG.model import Mmgnet


class MMGNet():
    def __init__(self, config):
        self.config = config
        self.model_name = self.config.NAME
        self.mconfig = mconfig = config.MODEL
        self.exp = config.exp
        self.save_res = config.EVAL
        self.update_2d = config.update_2d

        ''' Build dataset '''
        dataset = None
        if config.MODE == 'train':
            if config.VERBOSE: print('build train dataset')
            self.dataset_train = build_dataset(self.config, split_type='train_scans', shuffle_objs=True,
                                               multi_rel_outputs=mconfig.multi_rel_outputs,
                                               use_rgb=mconfig.USE_RGB,
                                               use_normal=mconfig.USE_NORMAL)
            self.dataset_train.__getitem__(0)

        if config.MODE == 'train' or config.MODE == 'trace':
            if config.VERBOSE: print('build valid dataset')
            self.dataset_valid = build_dataset(self.config, split_type='validation_scans', shuffle_objs=False,
                                               multi_rel_outputs=mconfig.multi_rel_outputs,
                                               use_rgb=mconfig.USE_RGB,
                                               use_normal=mconfig.USE_NORMAL)
            dataset = self.dataset_valid

        if config.MODE == 'eval':
            if config.VERBOSE: print('build valid dataset')
            self.dataset_valid = build_dataset(self.config, split_type='validation_scans', shuffle_objs=False,
                                               multi_rel_outputs=mconfig.multi_rel_outputs,
                                               use_rgb=mconfig.USE_RGB,
                                               use_normal=mconfig.USE_NORMAL)
            dataset = self.dataset_valid

        num_obj_class = len(self.dataset_valid.classNames)
        num_rel_class = len(self.dataset_valid.relationNames)
        self.num_obj_class = num_obj_class
        self.num_rel_class = num_rel_class

        if config.MODE == 'train':
            self.total = self.config.total = len(self.dataset_train) // self.config.Batch_Size
            self.max_iteration = self.config.max_iteration = int(
                float(self.config.MAX_EPOCHES) * len(self.dataset_train) // self.config.Batch_Size)
            self.max_iteration_scheduler = self.config.max_iteration_scheduler = int(
                float(100) * len(self.dataset_train) // self.config.Batch_Size)

        if config.MODE == "eval":
            self.total = self.config.total = 0
            self.max_iteration = self.config.max_iteration = 0
            self.max_iteration_scheduler = self.config.max_iteration_scheduler = 0

        ''' Build Model '''
        self.model = Mmgnet(self.config, num_obj_class, num_rel_class).to(config.DEVICE)
        self.samples_path = os.path.join(config.PATH, self.model_name, self.exp, 'samples')
        self.results_path = os.path.join(config.PATH, self.model_name, self.exp, 'results')
        self.trace_path = os.path.join(config.PATH, self.model_name, self.exp, 'traced')
        self.writter = None

        if not self.config.EVAL:
            pth_log = os.path.join(config.PATH, "logs", self.model_name, self.exp)
            self.writter = SummaryWriter(pth_log)



    @torch.no_grad()
    def data_processing_val(self, items):
        obj_points,rel_points, gt_class, gt_rel_cls, edge_indices, descriptor, batch_ids, scan_ids = items
        obj_points = obj_points.permute(0, 2, 1).contiguous()
        obj_points, gt_class, gt_rel_cls, edge_indices, descriptor, batch_ids = \
            self.cuda(obj_points, gt_class, gt_rel_cls, edge_indices, descriptor, batch_ids)
        return obj_points, gt_class, gt_rel_cls, edge_indices, descriptor, batch_ids, scan_ids



    def cuda(self, *args):
        return [item.to(self.config.DEVICE, non_blocking=True) for item in args]







