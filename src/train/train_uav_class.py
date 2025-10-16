# Шаг 0
# cd drone_angle/
# Шаг 1
# export PYTHONPATH="${PYTHONPATH}:/home/servml/Документы/code/Sofia/drone_angle"
# Шаг 2
# python3 src/train/train_uav_regression_new.py


from __future__ import print_function
from __future__ import division

import torch
import torch.nn as nn
import numpy as np
import gin
from pathlib import Path
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
import os
import time
###
from src.conf.train_conf import TrainConfig
from src.ds.gtauav_dl import ObjectUAVDatasetRegression
#
from src.utils.utils_train import enable_tf32, clear_memory, get_device
from src.utils.utils_file_dir import create_dir_tree
from src.train.opt import create_optimizer
#
from src.utils.utils_log import create_logger, double_dash_line
from src.models.regr_model.model import AngleModel
from torch.nn import functional as F
#
from src.train.criterion.metrics.r2_robust import multi_output_r2, robust_r2_score
from src.train.criterion.loss.mse_loss import mse_loss_fn, weighted_focal_l1_loss, weighted_focal_mse_loss, \
    focal_weighted_huber_loss
from src.utils.utils_file_dir import delete_non_empty_folder
from src.train.meter_and_display import AverageMeter, ProgressMeter
from torcheval.metrics import R2Score
from torchmetrics.regression import MeanAbsoluteError
from src.ds.visloc_ds import ObjectVisLocDatasetRegression

from src.ds.aug.aug_f import get_train_aug
# from src.ds.aug_kornia import build_train_augs


import time
import torchvision.transforms as T

from tqdm import tqdm

TORCH_USE_CUDA_DSA = True
cudnn.benchmark = True
plt.ion()  # interactive mode
num_cores = os.cpu_count()


def get_memory_info(device):
    """
    Функция вычисления используемого veram
    """
    free_vram, tot_vram = torch.cuda.memory.mem_get_info(device)
    used_v = tot_vram - free_vram
    return used_v


def get_vram_mb(device):
    """Currently allocated VRAM in MB."""
    return torch.cuda.memory_allocated(device) / 1024 ** 2


class TrainerUAVRegression():
    """
    Args:
       model_name: str: name of current model
       albert_config: AlbertConf : albert config object
       train_config: TrainConf: training config object
    """

    def __init__(self, model_name, train_config, input_config, fdir_config, nn_config, device, use_amp):
        self.config = train_config  # training config
        self.nn_config = nn_config
        self.model_name = model_name
        self.device = device
        self.show_per_step = self.config.show_per_step
        self.logger_name = f'{type(self).__name__}_{self.model_name}'
        print(f"---------------{self.logger_name} -----------------------------------------------------")

        self.logger = create_logger(log_name=self.logger_name)
        self.input_size = self.config.input_size  # vocabulary size
        #
        self.config.experiment_name = input_config.scaler_type
        # path to model directory to hold output results
        model_dir = f'{self.config.out_dir}/{model_name}_{self.input_size}_{self.config.experiment_name}'

        if os.path.exists(model_dir):
            delete_non_empty_folder(model_dir)

        # path to store info of model
        self.meta_dir = f'{model_dir}/meta'
        # path to store tensotboards results
        self.tb_dir = f'{self.meta_dir}/tb'

        # weights directory
        self.weights_dir = f'{model_dir}/weights'
        self.ckpt2model = f'{self.weights_dir}/best_model.pth'
        #
        # self.meta_test = f'{self.meta_dir}/test.csv'
        # self.meta_train = f'{self.meta_dir}/train.csv'
        #
        # arr dirs to hold results
        arr_dirs = [model_dir, self.meta_dir, self.tb_dir, self.weights_dir]
        self.logger.info('Creating subdirs for train process...')
        # create dir trees if absent
        create_dir_tree(arr_dirs)
        # norm value for gradient clipping op
        self.max_grad_norm = self.config.max_grad_norm
        # num steps for gradient clipping
        self.gradient_accumulator_steps = self.config.gradient_accumulation_steps
        # compute global batches size
        self.global_train_batch_size = self.config.train_batch_size * self.gradient_accumulator_steps
        self.logger.info("Initializing Datasets and Dataloaders...")
        # Create training and validation dataloaders
        # ds_train = ObjectUAVDatasetRegression(mode='train', fdir_cfg=fdir_config, input_cfg=input_config)
        # ds_test = ObjectUAVDatasetRegression(mode='test', fdir_cfg=fdir_config, input_cfg=input_config)
        ds_train = ObjectVisLocDatasetRegression(mode='train', fdir_cfg=fdir_config, input_cfg=input_config)
        ds_test = ObjectVisLocDatasetRegression(mode='test', fdir_cfg=fdir_config, input_cfg=input_config)

        self.config.data_size = len(ds_train)
        #

        self.train_dl = DataLoader(
            ds_train,
            batch_size=self.global_train_batch_size,
            shuffle=True,
            num_workers=min(num_cores, 8),  # don’t over-spawn
            pin_memory=True,  # faster transfer to GPU
            prefetch_factor=2,  # reduce memory spikes
            persistent_workers=True  # workers stay alive
        )

        self.test_dl = DataLoader(ds_test, batch_size=self.config.test_batch_size, shuffle=False,
                                  num_workers=num_cores, persistent_workers=False, pin_memory=False, drop_last=True)
        self.logger.info("Initialized Datasets and Dataloaders!")
        # initialize number steps for training procedure
        self.num_epochs = self.config.num_epochs
        self.num_batches_ds_train = len(self.train_dl)  # * 2
        self.num_batches_ds_test = len(self.test_dl)
        self.num_batches_per_epoch = self.num_batches_ds_train // self.gradient_accumulator_steps
        self.num_batches_total = self.num_batches_per_epoch * self.num_epochs
        # number of warmup steps for linear loss
        self.num_warmup_steps = self.config.num_warmup_steps
        if self.num_warmup_steps == 0:
            if self.config.warmup_proportion == 0:
                self.config.warmup_proportion = 0.1
            self.num_warmup_steps = round(self.num_batches_total * self.config.warmup_proportion)
        #
        self.logger.info('Format loaded model for new classification task...')
        #
        self.model = AngleModel(nn_conf=self.nn_config)
        self.model = self.model.to(self.device)
        #
        self.logger.info('Creating optimizers and scheduler for learning rate')

        self.metric_r2 = R2Score()

        self.metric_mae = MeanAbsoluteError().to(self.device)

        self.normalize = T.Normalize(mean=input_config.mean_val, std=input_config.std_val)

        # self.train_augs = build_train_augs(image_size=self.config.image_size)
        # self.train_augs.to(self.device)  # аугментации будут там же, где и модель
        # self.train_augs.train()           # не забываем train-режим

        self.use_amp = use_amp
        self.amp_dtype = torch.float16
        # sensibe defaults (PyTorch-style)
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=self.use_amp,
            init_scale=2.0 ** 16,
            growth_factor=2.0,
            backoff_factor=0.5,
            growth_interval=2000
        )

        # optimizer
        self.opt_func, self.lr_scheduler = create_optimizer(model=self.model, warmup_steps=self.num_warmup_steps,
                                                            initial_lr=self.config.initial_lr,
                                                            max_lr=self.config.max_lr,
                                                            weight_decay_rate=self.config.weight_decay_rate,
                                                            lr_decay_rate=self.config.lr_decay_rate,
                                                            opt_beta1=self.config.opt_beta1,
                                                            opt_beta2=self.config.opt_beta2,
                                                            opt_eps=self.config.opt_eps,
                                                            opt_type=self.config.opt_type,
                                                            lr_schedule_type=self.config.lr_schedule_type,
                                                            momentum=self.config.momentum,
                                                            use_lookahead_opt=self.config.use_lookahead_opt)
        #
        self.logger.info(
            f'\n'
            f'Model_name: {model_name}\n'
            f'Num epochs: {self.config.num_epochs}\n'
            f'Train batch size: {self.config.train_batch_size}\n'
            f'Global train batch size: {self.global_train_batch_size}\n'
            f'Number of batches in train dataset: {self.num_batches_ds_train}\n'
            f'Number of batches in one epoch: {self.num_batches_per_epoch}\n'
            f'Total number of batches for {self.num_epochs} epochs: {self.num_batches_total}\n'
            f'Num warmup steps: {self.num_warmup_steps}\n'
            f'Optimizer: {self.config.opt_type}\n'
            f'Scheduler learning rate: {self.config.lr_schedule_type}\n\n'
        )


    # Метод обучения модели
    def train_model(self):
        """"""
        self.best_val_loss = 888888
        self.count_batches = 0
        self.model = self.model.to(self.device)

        # Эпохи
        for epoch in range(self.num_epochs):

            self.cur_epoch = epoch
            self.logger.info(f'EPOCH: {self.cur_epoch} of {self.num_epochs}')
            self.logger_epoch = create_logger(f'{self.logger_name}_train_epoch_{self.cur_epoch}')
            print(f'{self.logger_name}_train_epoch_{self.cur_epoch}------------------------------------------------')
            self.model.train(True)
            # Метод тренить эпоху
            avg_loss_tot, avg_r2_tot = self.train_epoch_step()

            self.logger_epoch.info(double_dash_line())
            self.logger_epoch.info(
                f"Avg_loss_tot: {avg_loss_tot:.2f}\n"
                f"Avg_r2_tot: {avg_r2_tot:.2f}\n"
            )
            self.logger_epoch.info(double_dash_line())
            #
            with (open(f'{self.meta_dir}/{self.model_name}.txt', 'a') as o_f):
                o_f.write(
                    f'{self.cur_epoch}\t'
                    f'{avg_loss_tot:.2f}\t'
                    f'{avg_r2_tot:.2f}\n'
                )
            #
            val_loss_tot, val_r2_tot = self.eval_model()
            #
            if val_loss_tot < self.best_val_loss:
                self.best_val_loss = val_loss_tot
                self.logger_epoch.info('Saving model ...')
                state = {
                    'epoch': epoch,
                    'state_dict': self.model.state_dict(),
                    'optimizer': self.opt_func.state_dict(),
                    'lr_scheduler': self.lr_scheduler.state_dict(),
                }
                torch.save(state, f'{self.weights_dir}/best_model.pth')

            lr = self.lr_scheduler.get_lr()
            self.logger_epoch.info(f'Learning rate: {lr}')
            with open(f'{self.meta_dir}/lr_{self.model_name}.txt', 'a') as o_f:
                o_f.write(f'{self.cur_epoch}\t{lr}\n')

            self.lr_scheduler.step(val_loss_tot)

        t_time = sum(arr_time) / self.num_epochs

        with open(f'{self.meta_dir}/{self.model_name}_time.txt', 'a') as o_f:
            o_f.write(f"{t_time:.2f}\n")


    # Тренировка одной эпохи
    def train_epoch_step(self):
        self.start = time.time()
        loss_total_meter = AverageMeter("Loss_total", ":.2f")
        r2_total_meter = AverageMeter("MAE_total", ":.2f")
        progress = ProgressMeter(len(self.train_dl), [loss_total_meter, r2_total_meter], prefix='Train: ')

        for i_batch, batch in enumerate(self.train_dl):

            image, x = batch
            img_tensor = image.to(self.device, non_blocking=True)

            img_tensor = img_tensor.float() / 255.0  # Convert to [0,1]
            # img_tensor = self.train_augs(img_tensor)
            img_tensor = self.normalize(img_tensor)

            x_tensor = x.to(self.device, non_blocking=True)


            if self.use_amp:
                with torch.cuda.amp.autocast(dtype=self.amp_dtype):
                    pred = self.model(img_tensor, is_train=True, targets=x_tensor, epoch=self.cur_epoch)
            else:
                    pred = self.model(img_tensor, is_train=True, targets=x_tensor, epoch=self.cur_epoch)

            loss = weighted_focal_mse_loss(pred, x_tensor)

            # Metrics can be outside autocast
            r2 = self.metric_mae(pred, x_tensor)
            # Optim step (AMP-aware)
            self.opt_func.zero_grad(set_to_none=True)

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.opt_func)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                # Step & update scale if loss was finite
                self.scaler.step(self.opt_func)
                # mem_after_scaler_step = torch.cuda.memory_allocated(self.device) / 1024 ** 2
                self.scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.opt_func.step()

            # Bookkeeping (unchanged)
            loss_total_meter.update(loss.item(), img_tensor.size(0))
            r2_total_meter.update(r2.item(), img_tensor.size(0))
            if (i_batch + 1) % self.show_per_step == 0 or self.show_per_step == 0 or i_batch == len(self.train_dl):
                progress.display(i_batch)
            with open(f'{self.meta_dir}/{self.model_name}_epoch_{self.cur_epoch}.txt', 'a') as o_f:
                o_f.write(f'{i_batch}\t{loss_total_meter.avg:.2f}\t{r2_total_meter.avg:.2f}\n')
            if self.count_batches < self.num_warmup_steps:
                self.lr_scheduler.step()

                #
            with open(f'{self.meta_dir}/{self.model_name}_epoch_{self.cur_epoch}.txt', 'a') as o_f:
                o_f.write(
                    f'{i_batch}\t'
                    f'{loss_total_meter.avg:.2f}\t'
                    f'{r2_total_meter.avg:.2f}\n'
                )
                #
            if self.count_batches < self.num_warmup_steps:
                self.lr_scheduler.step()



        return loss_total_meter.avg, r2_total_meter.avg

    def eval_model(self):
        self.model.eval()
        loss_total_meter = AverageMeter("Loss_total", ":.2f")
        r2_total_meter = AverageMeter("MAE_total", ":.2f")
        with torch.no_grad():
            for i_batch, batch in enumerate(self.test_dl):
                image, x = batch
                img_tensor = image.to(self.device, non_blocking=True)
                img_tensor = img_tensor.float() / 255.0  # Convert to [0,1]
                img_tensor = self.normalize(img_tensor)
                x_tensor = x.to(self.device, non_blocking=True)

                for i in range(x_tensor.shape[1]):
                    x_tensor[:, i] = torch.clamp(x_tensor[:, i], -1.0, 1.0)  # Example range based on pitch

                with torch.cuda.amp.autocast(dtype=self.amp_dtype):
                    pred = self.model(img_tensor, is_train=False, epoch=self.cur_epoch)
                    loss = weighted_focal_mse_loss(pred, x_tensor)
                r2 = self.metric_mae(pred, x_tensor)
                loss_total_meter.update(loss.item(), img_tensor.size(0))
                r2_total_meter.update(r2.item(), img_tensor.size(0))

        #
        self.logger_epoch.info(
            f'Test loss_tot: {loss_total_meter.avg:.2f}\n'
            f'Test mae_tot: {r2_total_meter.avg:.2f}\n'
        )
        #
        with open(f'{self.meta_dir}/{self.model_name}_test.txt', 'a') as o_f:
            o_f.write(
                f'{self.cur_epoch}\t'
                f'{loss_total_meter.avg:.2f}\t'
                f'{r2_total_meter.avg:.2f}\n'
            )
        return loss_total_meter.avg, r2_total_meter.avg

    def load_model_from_ckpt(self):
        """"""
        device = torch.device(self.nn_config.device)
        ckpt = torch.load(self.ckpt2model, map_location=device, weights_only=False)
        state_dict = None
        if type(ckpt) == dict:
            if 'model' in ckpt.keys():
                state_dict = ckpt['model']
            elif 'state_dict' in ckpt.keys():
                state_dict = ckpt['state_dict']
            else:
                state_dict = ckpt
        else:
            state_dict = ckpt

        try:
            self.model.load_state_dict(state_dict)
        except:
            missing_keys, unexpected_keys = self.model.load_state_dict(torch.load(self.ckpt2model), False)


def main_func():
    cudnn.benchmark = True
    logger = create_logger("InitOp")
    logger.info(double_dash_line())
    from src.conf.base_conf import get_fdir_cfg, get_inputval_cfg
    from src.conf.train_conf import get_train_cfg
    from src.conf.nn_conf import get_nn_cfg
    from src.utils.utils_file_dir import get_proj_dir
    proj_dir = get_proj_dir()
    path2cfg = fr'{get_proj_dir()}in/config_files/'
    fdir_conf = get_fdir_cfg(path2cfg)
    input_conf = get_inputval_cfg(path2cfg)
    nn_conf = get_nn_cfg(path2cfg)
    train_conf = get_train_cfg(path2cfg)
    logger.info('Loaded configs!')

    clear_memory()
    # logger.info('Cleared memory')
    device = get_device()
    enable_tf32()
    logger.info(f'Loading model --> {nn_conf.model_name}...')
    logger.info(f'Model {nn_conf.model_name} loaded!')
    trainer_obj = TrainerUAVRegression(model_name=nn_conf.model_name,
                                       train_config=train_conf, input_config=input_conf,
                                       fdir_config=fdir_conf, nn_config=nn_conf,
                                       device=device, use_amp=False)
    trainer_obj.train_model()


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(device=0, fraction=0.4)

    main_func()
