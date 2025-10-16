# -*- coding: utf-8 -*-

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import gin

@gin.configurable
class TrainConfig():
    def __init__(self, input_size=224, drop_rate=0.2, feat_ext=False, use_swa=False,
                 train_batch_size=64, test_batch_size=16, num_epochs=50,
                 lr_scheduler_in_epoch=False,
                 lr_schedule_type="reducelr_plateau", opt_type="lamb", use_lookahead_opt=True,
                 weight_decay_rate=0.01, opt_beta1=0.9, opt_beta2=0.999, opt_eps=1e-6, momentum=0.9,
                 initial_lr=1e-10, max_lr=0.1, final_lr=1e-4, final_lr_scale=0.05,
                 lr_decay_rate=0.3, step_size=2, warmup_proportion=0.1, num_warmup_steps=0,
                 loss_func_type='cse', label_smooth_coef=0.2, swa_coef=0.4,
                 use_clip_grad=True, show_per_step=20, gradient_accumulation_steps=4,  max_grad_norm=1.0,
                 total_steps=0,  save_freq=50,  random_seed=12345, use_amp=False,
                 out_dir='', experiment_name=''):
        """
            Args:
                input_size : size of input tensor image
                drop_rate : coefficient of dropout op
                feat_ext : freeze all layers except classifier or not
                just_linear :  use Linear classifier or more complicated
                train_batch_size: size of batch for training data
                test_batch_size: size of batch for testing data
                num_epochs: number of epoch in training op
                buffer_size; size of buffer for preprocessing data
                random_seed=12345,
                opt_type: type of used optimizer ('lamb', 'adamw')
                use_lookahead_opt: use lookahead optimizer on top of optimizer function (True - use)
                use_clip_grad: use clipping op for gradients (True) or not (False)
                lr_schedule_type: ['assym_ml', 'assym_sl', 'bce', 'cse', 'soft_cse',  'jsd_cse']
                opt_beta1: beta1 coefficient for optimizer
                opt_beta2: beta2 coefficient for optimizer
                opt_epsilon: epsiolon value for optimizer
                initial_lr: value for initital learning
                warmup_proportion: coefficient of warm_up; warm_up = warmup_proportion * data_size
                show_per_step: how often print out info about training procedure
                gradient_accumulation_steps: number of steps/batches to accumulate gradients
                max_grad_norm: value of maximum gradient norm
                total_steps: number of steps in training process
                num_warmup_steps: number of warmup steps to adjust learning rate (lr schedule)
                save_freq: how often to save models
            """
        self.input_size = input_size
        self.drop_rate = drop_rate
        self.feat_ext = feat_ext
        self.use_swa = use_swa

        self.train_batch_size = train_batch_size
        self.test_batch_size = test_batch_size
        self.num_epochs = num_epochs
        self.lr_scheduler_in_epoch = lr_scheduler_in_epoch
        self.lr_schedule_type = lr_schedule_type
        self.opt_type = opt_type
        self.use_lookahead_opt = use_lookahead_opt
        self.weight_decay_rate = weight_decay_rate
        self.opt_beta1 = opt_beta1
        self.opt_beta2 = opt_beta2
        self.opt_eps = opt_eps
        self.momentum = momentum
        self.initial_lr = initial_lr
        self.max_lr = max_lr
        self.final_lr = final_lr
        self.final_lr_scale = final_lr_scale
        self.lr_decay_rate = lr_decay_rate
        self.step_size = step_size

        self.warmup_proportion = warmup_proportion
        self.num_warmup_steps = num_warmup_steps
        self.loss_func_type = loss_func_type
        self.label_smooth_coef = label_smooth_coef
        self.swa_coef = swa_coef
        self.use_clip_grad = use_clip_grad
        self.show_per_step = show_per_step
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.max_grad_norm = max_grad_norm
        self.total_steps = total_steps
        self.save_freq = save_freq
        self.random_seed = random_seed
        self.use_amp = use_amp
        self.out_dir = out_dir
        self.experiment_name = experiment_name



def get_train_cfg(path2cfg):
    gin_cfg = f"{path2cfg}train.gin"
    gin.parse_config_file(gin_cfg)
    input_obj = TrainConfig()
    return input_obj



if __name__ == "__main__":
    pass