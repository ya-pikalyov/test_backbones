# https://neptune.ai/blog/how-to-choose-a-learning-rate-scheduler
# https://d2l.ai/chapter_optimization/lr-scheduler.html
# https://towardsdatascience.com/the-best-learning-rate-schedules-6b7b9fb72565
# https://towardsdatascience.com/a-visual-guide-to-learning-rate-schedulers-in-pytorch-24bbb262c863
# https://huggingface.co/docs/timm/reference/schedulers
# https://github.com/Tony-Y/pytorch_warmup

# https://jdhao.github.io/2020/08/14/warmup_maskrcnn_how_does_it_work/
# https://datascience.stackexchange.com/questions/55991/in-the-context-of-deep-learning-what-is-training-warmup-steps
# https://stackabuse.com/learning-rate-warmup-with-cosine-decay-in-keras-and-tensorflow/
# https://stackoverflow.com/questions/55933867/what-does-learning-rate-warm-up-mean
# https://www.programmersought.com/article/76184871189/
# https://daydreamatnight.github.io/2022/03/08/learning-rate-schedule/
# https://www.programmersought.com/article/76184871189/


from src.train.lr_scheduler_v2.warmup_reduce_lr_on_plateau_scheduler import WarmupReduceLROnPlateauScheduler
from src.train.opt.opt_modules import *
import torch_optimizer as optim

arr_opt = ['lamb', 'lion', 'adamw', 'adam', 'adafactor', 'ranger']
arr_lr_sch = ['reducelr_plateau']

def create_optimizer(model, warmup_steps,
                     initial_lr=0.000176, max_lr=1e-4, lr_decay_rate=0.3, weight_decay_rate=0.01,
                     opt_beta1=0.9, opt_beta2= 0.999, opt_eps=1e-6,
                     opt_type='lamb', lr_schedule_type='reducelr_plateau',
                     momentum=0.9, use_lookahead_opt=True):
    """
    Args:
       initial_lr:
       num_train_steps:
       num_warmup_steps:
       weight_decay_rate:
       opt_type:
       opt_beta1:
       opt_beta2:
       opt_epsilon:
       momentum
       use_lookahead_opt
    Returns:
    """
    assert opt_type in arr_opt, f"opt_type should be {arr_opt}"
    assert lr_schedule_type in lr_schedule_type, f"lr_schedule_type should be {arr_lr_sch}"
    opt_type = 'adam' if opt_type in ['lamb', 'adamw', 'lion', 'radam'] and weight_decay_rate == 0 else opt_type
    optimizer, lr_scheduler = None, None

    '''if opt_type == 'lion':
        optimizer = Lion(model.parameters(),
                         lr=initial_lr, betas=(opt_beta1, opt_beta2), weight_decay=weight_decay_rate,
                         use_triton=False)
    elif opt_type == 'lamb':
        optimizer = Lamb(model.parameters(),lr=initial_lr, betas=(opt_beta1, opt_beta2), eps=opt_eps,
                         weight_decay=weight_decay_rate)
    elif opt_type == 'adamw':
        optimizer = AdamW(model.parameters(),lr=initial_lr, betas=(opt_beta1, opt_beta2), eps=opt_eps,
                          weight_decay=weight_decay_rate)

    if use_lookahead_opt: optimizer = Lookahead(optimizer)
    '''
    if opt_type == 'adamw':
        optimizer = AdamW(model.parameters(), lr=initial_lr, betas=(opt_beta1, opt_beta2), eps=opt_eps,
                         weight_decay=weight_decay_rate)
    else:
        optimizer = optim.Ranger(model.parameters(), lr=initial_lr, alpha=0.5, k=6, N_sma_threshhold=5,
                             betas=(opt_beta1, opt_beta2), eps=opt_eps, weight_decay=weight_decay_rate
    )


    if lr_schedule_type == 'reducelr_plateau':
        lr_scheduler = WarmupReduceLROnPlateauScheduler(optimizer, init_lr=initial_lr, peak_lr=max_lr,
                                                        warmup_steps=warmup_steps, patience=1, factor=lr_decay_rate,
                                                        )
    return optimizer, lr_scheduler