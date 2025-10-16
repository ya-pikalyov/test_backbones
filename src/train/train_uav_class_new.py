from __future__ import print_function, division
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os, time
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn
from torch.cuda.amp import GradScaler, autocast
from torcheval.metrics.functional import multiclass_f1_score
from tqdm import tqdm
from pathlib import Path
from torch.nn import CrossEntropyLoss
from torchmetrics.classification import MulticlassF1Score

# === Project imports ===
from src.conf.train_conf import TrainConfig
from src.conf.base_conf import get_fdir_cfg, get_inputval_cfg
from src.conf.nn_conf import get_nn_cfg
from src.utils.utils_train import enable_tf32, clear_memory, get_device
from src.utils.utils_file_dir import create_dir_tree, delete_non_empty_folder, get_proj_dir
from src.utils.utils_log import create_logger, double_dash_line
from src.train.opt import create_optimizer
from src.train.meter_and_display import AverageMeter, ProgressMeter
from src.models.class_m.class_model_new import UAVClassModel
#from src.models.class_m.class_model import UAVClassModel
from src.ds.ucmerced_ds_new_v2 import UCMercedDataset
from src.train.criterion.loss.focal_loss_raw import FocalLoss



# === class weight computation for UC Merced ===
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
import torch

def compute_class_weights_ucmerced(fdir_cfg):
    """
    Compute inverse-frequency class weights for UC Merced.
    Uses the train CSV and folder names from fdir_cfg.
    Returns torch.FloatTensor of length = num_classes.
    """
    path_train_csv = Path(fdir_cfg.ucmerced_train_csv)
    img_root = Path(fdir_cfg.PATH2UCMERCED) / "Images"

    df = pd.read_csv(path_train_csv, sep="\t")
    all_classes = sorted([p.name for p in img_root.iterdir() if p.is_dir()])
    le = LabelEncoder().fit(all_classes)
    y = le.transform(df["label"].tolist())

    counts = np.bincount(y)
    freq = counts / counts.sum()

    # inverse frequency → normalize
    weights = 1.0 / (freq + 1e-6)
    weights = weights / weights.sum() * len(weights)

    print("=== UC Merced class weights ===")
    for cls_name, w in zip(all_classes, weights):
        print(f"{cls_name:25s}: {w:.3f}")

    return torch.tensor(weights, dtype=torch.float32)


# ============================================================
# === top-k metrics
# ============================================================
@torch.no_grad()
def top_k_accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1, 5)):
    """
    Computes the top-k accuracies for given k values.
    output: [B, C] logits
    target: [B]
    Returns a list: [top1_acc, top5_acc, ...]
    """
    maxk = max(topk)
    batch_size = target.size(0)

    # Get indices of top-k predictions per sample
    _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)  # [B, maxk]
    pred = pred.t()  # → [maxk, B]

    # Compare each top-k prediction with true labels
    correct = pred.eq(target.view(1, -1).expand_as(pred))  # [maxk, B]

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append((correct_k / batch_size).item())
    return res


# ============================================================
# === Trainer Class for UC Merced Classification
# ============================================================
class TrainerUCMercedClassification:
    def __init__(self, model_name, train_config, input_config, fdir_config, nn_config, device, use_amp):
        self.config = train_config
        self.device = device
        self.model_name = model_name
        self.use_amp = use_amp
        self.logger = create_logger(f"TrainerUCMerced_{self.model_name}")

        # === Paths ===
        model_dir = f"{self.config.out_dir}/{model_name}_UCMercedClass"
        if os.path.exists(model_dir):
            delete_non_empty_folder(model_dir)

        self.meta_dir = f"{model_dir}/meta"
        self.weights_dir = f"{model_dir}/weights"
        create_dir_tree([model_dir, self.meta_dir, self.weights_dir])

        # === Dataset ===
        self.logger.info("Initializing UC Merced dataset...")
        ds_train = UCMercedDataset("train", input_config, fdir_config)
        ds_val = UCMercedDataset("test", input_config, fdir_config)
        self.num_classes = len(ds_train.lab2id.classes_)
        nn_config.num_classes = self.num_classes

        self.train_dl = DataLoader(ds_train, batch_size=self.config.train_batch_size, shuffle=True,
                                   num_workers=8, pin_memory=True)
        self.val_dl = DataLoader(ds_val, batch_size=self.config.test_batch_size, shuffle=False,
                                 num_workers=4, pin_memory=True)

        # === Model ===
        self.logger.info("Initializing classification model...")
        self.model = UAVClassModel(nn_conf=nn_config)
        self.model = self.model.to(self.device)
        #self.model.freeze_backbone(False)

        # === Optimizer / Scheduler ===
        self.opt_func, self.lr_scheduler = create_optimizer(
            model=self.model,
            warmup_steps=self.config.num_warmup_steps,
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
            use_lookahead_opt=self.config.use_lookahead_opt
        )

        # === Loss and Metrics ===
        #self.criterion = FocalLossMulticlass(gamma=2.0)
        self.loss_fn_train = CrossEntropyLoss(weight=ds_train.class_weights / ds_train.class_weights.sum(), label_smoothing=0.05)
        self.loss_fn_test = CrossEntropyLoss(weight=ds_val.class_weights / ds_val.class_weights.sum(), label_smoothing=0.05)


        # === Compute class weights dynamically ===
        # alpha = compute_class_weights_ucmerced(fdir_config).to(device)
        #num_classes = len(alpha)

        #alpha = torch.pow(alpha, 0.5)
        #alpha = alpha / alpha.sum() * len(alpha)

        #self.criterion = FocalLoss(gamma=2, alpha=alpha,
        #                           task_type='multi-class', num_classes=self.num_classes, reduction='mean')

        self.use_amp = True
        self.amp_dtype = torch.float16
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=self.use_amp,
            init_scale=2.0 ** 16,
            growth_factor=2.0,
            backoff_factor=0.5,
            growth_interval=2000
        )
        self.metric_f1 = MulticlassF1Score(num_classes=self.num_classes, average="weighted").to(self.device)
        self.best_val_loss = float("inf")
        self.logger.info("Trainer initialized successfully!")

    # --------------------------------------------------------
    def train_epoch(self, epoch):
        self.model.train()
        loss_meter = AverageMeter("Loss")
        f1_meter = AverageMeter("F1_weighted")
        top1_meter = AverageMeter("Top1")
        top5_meter = AverageMeter("Top5")

        for i, (images, labels) in enumerate(tqdm(self.train_dl, desc=f"Train {epoch}")):
            images, labels = images.to(self.device), labels.to(self.device)

            with autocast(enabled=self.use_amp):
                logits = self.model(images)
                loss = self.loss_fn_train(logits, labels)
                #loss = self.criterion(logits, labels)

            top1, top5 = top_k_accuracy(logits, labels)
            self.metric_f1.update(logits, labels)
            f1 = self.metric_f1.compute().item()
            self.metric_f1.reset()
            self.opt_func.zero_grad(set_to_none=True)

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.opt_func)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                # Step & update scale if loss was finite
                self.scaler.step(self.opt_func)
                self.scaler.update()
            else:
                loss.backward()
                #self.inspect_grads(self.model, i_batch)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.opt_func.step()

            loss_meter.update(loss.item(), images.size(0))
            top1_meter.update(top1, images.size(0))
            top5_meter.update(top5, images.size(0))
            f1_meter.update(f1, images.size(0))

            if (i + 1) % self.config.show_per_step == 0:
                self.logger.info(f"[Train Step {i+1}] "
                                 f"Loss {loss_meter.avg:.4f} | F1 {f1_meter.avg:.4f} | "
                                 f"Top1 {top1_meter.avg:.4f} | Top5 {top5_meter.avg:.4f}")

            with open(f'{self.meta_dir}/{self.model_name}_epoch_{epoch}.txt', 'a') as o_f:
                    o_f.write(
                                f'{i}\t'
                                f'{loss_meter.avg:.2f}\t'
                                f'{f1_meter.avg:.2f}\t'
                                f'{top1_meter.avg:.2f}\t'
                                f'{top5_meter.avg:.2f}\n'
                            )
        return loss_meter.avg, f1_meter.avg, top1_meter.avg, top5_meter.avg

    # --------------------------------------------------------
    @torch.no_grad()
    def validate(self, epoch):
        self.model.eval()
        loss_meter = AverageMeter("Val_Loss")
        f1_meter = AverageMeter("Val_F1")
        top1_meter = AverageMeter("Val_Top1")
        top5_meter = AverageMeter("Val_Top5")

        for images, labels in tqdm(self.val_dl, desc=f"Validate {epoch}"):
            images, labels = images.to(self.device), labels.to(self.device)
            #with autocast(enabled=self.use_amp):
            logits = self.model(images)
            loss = self.loss_fn_test (logits, labels)
            #loss = self.criterion(logits, labels)
            top1, top5 = top_k_accuracy(logits, labels)
            self.metric_f1.update(logits, labels)
            f1 = self.metric_f1.compute().item()
            self.metric_f1.reset()
            #
            loss_meter.update(loss.item(), images.size(0))
            top1_meter.update(top1, images.size(0))
            top5_meter.update(top5, images.size(0))
            f1_meter.update(f1, images.size(0))

        return loss_meter.avg, f1_meter.avg, top1_meter.avg, top5_meter.avg

    # --------------------------------------------------------
    def train_model(self):
        self.logger.info("=== Start training UC Merced classification ===")
        for epoch in range(1, self.config.num_epochs + 1):
            self.logger.info(double_dash_line())
            self.logger.info(f"Epoch {epoch}/{self.config.num_epochs}")
            train_loss, train_f1, top1, top5 = self.train_epoch(epoch)
            self.logger.info(f"[Train {epoch}] Loss {train_loss:.4f} | F1 {train_f1:.4f} | "
                             f"Top1 {top1:.4f} | Top5 {top5:.4f}")
            with open(f'{self.meta_dir}/{self.model_name}_train.txt', 'a') as o_f:
                    o_f.write(
                                f'{epoch}\t'
                                f'{train_loss:.2f}\t'
                                f'{train_f1:.2f}\t'
                                f'{top1:.2f}\t'
                                f'{top5:.2f}\n'
                            )

            val_loss, val_f1, val_top1, val_top5 = self.validate(epoch)
            self.logger.info(f"[Val {epoch}] Loss {val_loss:.4f} | F1 {val_f1:.4f} | "
                             f"Top1 {val_top1:.4f} | Top5 {val_top5:.4f}")

            with open(f'{self.meta_dir}/{self.model_name}_test.txt', 'a') as o_f:
                    o_f.write(
                                f'{epoch}\t'
                                f'{val_loss:.2f}\t'
                                f'{val_f1:.2f}\t'
                                f'{val_top1:.2f}\t'
                                f'{val_top5:.2f}\n'
                            )

            self.lr_scheduler.step(val_loss)

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                torch.save(self.model.state_dict(), f"{self.weights_dir}/best_model.pth")
                self.logger.info(f"✅ Saved new best model at epoch {epoch} (val_loss={val_loss:.4f})")


def main_func():
    cudnn.benchmark = True
    logger = create_logger("Init_UCMercedClass")
    logger.info(double_dash_line())

    from src.conf.train_conf import get_train_cfg
    proj_dir = get_proj_dir()
    path2cfg = f"{proj_dir}in/config_files/"
    fdir_conf = get_fdir_cfg(path2cfg)
    input_conf = get_inputval_cfg(path2cfg)
    nn_conf = get_nn_cfg(path2cfg)
    train_conf = get_train_cfg(path2cfg)

    clear_memory()
    device = get_device()
    enable_tf32()

    trainer = TrainerUCMercedClassification(
        model_name=nn_conf.model_name,
        train_config=train_conf,
        input_config=input_conf,
        fdir_config=fdir_conf,
        nn_config=nn_conf,
        device=device,
        use_amp=True
    )
    trainer.train_model()


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.4, 0)
    main_func()
