from torchvision import datasets, transforms
from torch.utils.data import Dataset
import pandas as pd
import os


import os
from pathlib import Path
import pandas as pd
import dask.dataframe as dd
from dask_ml.model_selection import train_test_split
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from sklearn.preprocessing import LabelEncoder
import torch
from src.utils.utils_log import create_logger
from pathlib import Path
from sklearn.model_selection import train_test_split

import dask.dataframe as dd
from dask import delayed
import pandas as pd

from dask import delayed
import dask.dataframe as dd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import pandas as pd
import torch
import os
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
import math
import numpy as np
from albumentations.core.transforms_interface import ImageOnlyTransform
import random
from tqdm import tqdm

def var_to_std_range(vmin, vmax):
    return (math.sqrt(vmin/255.0), math.sqrt(vmax/255.0))

@delayed
def stratified_split_partition(df, test_size=0.2, seed=42):

    train_parts, test_parts = [], []
    for label, group in df.groupby("label"):
        tr, te = train_test_split(group, test_size=test_size, random_state=seed, shuffle=True)
        train_parts.append(tr)
        test_parts.append(te)
    return pd.concat(train_parts), pd.concat(test_parts)



class JPEGCompress(ImageOnlyTransform):
    def __init__(self, quality_lower=55, quality_upper=95, always_apply=False, p=0.5):
        super().__init__(p=p)
        self.ql = int(quality_lower)
        self.qu = int(quality_upper)

    def apply(self, img, quality=90, **params):
        # ожидаем uint8 BGR/RGB с C=1/3/4 каналами до Normalize
        has_alpha = (img.ndim == 3 and img.shape[2] == 4)
        if has_alpha:
            rgb = img[..., :3]
            alpha = img[..., 3]
        else:
            rgb = img

        # cv2.imencode требует uint8
        if rgb.dtype != np.uint8:
            rgb8 = np.clip(rgb, 0, 255).astype(np.uint8)
        else:
            rgb8 = rgb

        ok, buf = cv2.imencode('.jpg', rgb8, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return img  # fallback без изменений

        dec = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if has_alpha:
            if dec.ndim == 2:  # grayscale после декодирования
                dec = cv2.cvtColor(dec, cv2.COLOR_GRAY2BGR)
            dec = np.dstack([dec, alpha])

        return dec

    def get_params(self):
        return {"quality": random.randint(self.ql, self.qu)}

def get_info_ucmerced(file_dir_config):
    """"""
    train_ratio = 0.8
    path_ucmerced_imgs = Path(f'{file_dir_config.PATH2UCMERCED}//Images//')
    records = []
    for class_dir in sorted(path_ucmerced_imgs.iterdir()):
        if not class_dir.is_dir():
            continue
        label = class_dir.name
        images = sorted(class_dir.glob("*.tif")) + sorted(class_dir.glob("*.jpg")) + sorted(class_dir.glob("*.png"))
        for img_path in images:
            records.append((str(img_path), label))

    images = list(class_dir.glob("*.tif")) + \
             list(class_dir.glob("*.jpg")) + \
             list(class_dir.glob("*.png"))

    print(f"Collected {len(images)} //Images//'samples.")

    # Convert to pandas first, then to Dask
    df = pd.DataFrame(records, columns=file_dir_config.ucmerced_columns)
    ddf = dd.from_pandas(df, npartitions=8)

    # Apply delayed correctly
    split_result = stratified_split_partition(ddf.compute())
    train_delayed = split_result.map(lambda x: x[0])  # ❌ invalid
    # ✅ Instead, unpack *after* compute:
    train_df, test_df = split_result.compute()
    train_ddf = dd.from_pandas(train_df, npartitions=1)
    test_ddf = dd.from_pandas(test_df, npartitions=1)


    train_ddf.to_csv(file_dir_config.ucmerced_train_csv, index=False,
                     sep='\t',
                     columns=file_dir_config.ucmerced_columns,
                     single_file=True
                     )
    test_ddf.to_csv(file_dir_config.ucmerced_test_csv, index=False,
                     sep='\t',
                     columns=file_dir_config.ucmerced_columns,
                    single_file=True
                     )



@torch.no_grad()
def get_mean_std(loader, max_batches=None, device="cpu"):
    """
    Compute per-channel mean and std of images from a PyTorch DataLoader.

    Args:
        loader: torch.utils.data.DataLoader
            DataLoader yielding batches of images (B, C, H, W)
        max_batches: int or None
            If set, limits the number of batches to process (useful for large datasets)
        device: str
            Device for intermediate tensor operations ("cpu" or "cuda")

    Returns:
        mean: torch.Tensor of shape [C]
        std:  torch.Tensor of shape [C]
    """
    channel_sum = None
    channel_sq_sum = None
    n_pixels = 0

    for i, batch in enumerate(tqdm(loader, desc="Computing mean/std")):
        # Extract images
        if isinstance(batch, (list, tuple)):
            data = batch[0]
        elif isinstance(batch, dict):
            data = batch.get("image") or batch.get("img") or next(iter(batch.values()))
        else:
            data = batch

        # Move to device
        data = data.to(device, non_blocking=True)

        # Ensure float
        if not torch.is_floating_point(data):
            data = data.float()

        # Normalize range if necessary
        if data.max() > 1.0:
            data = data / 255.0

        b, c, h, w = data.shape
        pixels = b * h * w

        s = data.sum(dim=(0, 2, 3))
        s2 = (data ** 2).sum(dim=(0, 2, 3))

        if channel_sum is None:
            channel_sum = s.double()
            channel_sq_sum = s2.double()
        else:
            channel_sum += s.double()
            channel_sq_sum += s2.double()

        n_pixels += pixels

        if max_batches is not None and i + 1 >= max_batches:
            break

    mean = channel_sum / n_pixels
    std = torch.sqrt(channel_sq_sum / n_pixels - mean ** 2)

    return mean.float(), std.float()


# --- New helper: get class list once from folders ---
def get_ucmerced_classes(root_images_dir: Path):
    # e.g. .../UCMerced_LandUse/Images/<class>/
    return sorted([p.name for p in root_images_dir.iterdir() if p.is_dir()])

import albumentations as A
from albumentations.pytorch import ToTensorV2

def get_ucmerced_augment(H=256, W=256, mean=(0.4834, 0.4901, 0.4502), std=(0.2140, 0.1977, 0.1918)):
    return A.Compose([
        # ===== Geometric / spatial augmentations =====
        A.RandomResizedCrop(height=H, width=W, scale=(0.6, 1.0), ratio=(0.9, 1.1), p=1.0),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=25, border_mode=0, p=0.6),
        A.Perspective(scale=(0.03, 0.08), p=0.15),

        # flips are safe because aerial imagery has no canonical orientation
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.25),

        # ===== Photometric augmentations (lighting / season / camera) =====
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=1),
            A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05, p=1),
            A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=20, val_shift_limit=15, p=1),
            A.RandomGamma(gamma_limit=(80, 120), p=1),
        ], p=0.5),

        # ===== Sensor and texture noise =====
        A.OneOf([
            A.GaussNoise(var_to_std_range(5.0, 20.0), mean_range = (0.0, 0.0), per_channel=True, p=1,
                         noise_scale_factor = 1),
            A.ISONoise(color_shift=(0.01, 0.04), intensity=(0.08, 0.25), p=1),
            JPEGCompress(quality_lower=65, quality_upper=95),
            A.Downscale(scale_range=(0.85, 0.95)),
        ], p=0.3),

        # ===== Blur and sharpening (simulate focus variance) =====
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=1),
            A.GaussianBlur(blur_limit=(3, 5), p=1),
            A.Sharpen(alpha=(0.05, 0.15), lightness=(0.9, 1.1), p=1),
        ], p=0.2),

        # ===== Occlusion / Cutout =====
        A.CoarseDropout(num_holes_range=(1, 1),
                        hole_height_range=(0.04, 0.08),
                        hole_width_range=(0.04, 0.08),
                        fill=0, p=0.1),
        # ===== Final normalization =====
        A.Normalize(mean=mean, std=std),
        ToTensorV2(),
    ])



class UCMercedDataset(Dataset):
    def __init__(self, mode, input_cfg, fdir_cfg):
        assert mode in ["train", "test"]
        self._mode = mode
        self.input_cfg = input_cfg
        self.fdir_cfg = fdir_cfg

        # === GLOBAL, CONSISTENT ENCODER FIT ON ALL CLASSES ===
        img_root = Path(fdir_cfg.PATH2UCMERCED) / "Images"
        all_classes = get_ucmerced_classes(img_root)          # <- consistent order
        self.lab2id = LabelEncoder()
        self.lab2id.fit(all_classes)                          # not per-split anymore

        '''
        A.RandomCrop(self.h, self.w, p=0.2),
                #A.CenterCrop(self.h, self.w, p=0.2),
                #A.Resize(self.h, self.w),
                A.ShiftScaleRotate(shift_limit=0.2, scale_limit=0.2, rotate_limit=30, p=0.5),
                A.RGBShift(r_shift_limit=25, g_shift_limit=25, b_shift_limit=25, p=0.5),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.RandomRotate90(p=0.2),
        '''

        # --- augs ---
        if self._mode == "train":
            self.H, self.W = input_cfg.height_train, input_cfg.width_train
            '''
            self.transform = A.Compose([
                A.RandomResizedCrop(size=(self.H, self.W), scale=(0.8, 1.0)),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.2),
                A.RandomRotate90(p=0.3),
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.7),
                A.OneOf([
                    A.MotionBlur(p=0.2),
                    A.GaussianBlur(p=0.2),
                    A.MedianBlur(blur_limit=3, p=0.1),
                ], p=0.2),
                A.Normalize(mean=(0.485, 0.456, 0.406),
                            std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ])

            '''
            self.transform = get_ucmerced_augment(H=self.H, W=self.W, mean=(0.4834, 0.4901, 0.4502),
                                                                      std=(0.2140, 0.1977, 0.1918))
        else:
            self.H, self.W = input_cfg.height_test, input_cfg.width_test
            self.transform = A.Compose([                     # BUGFIX: use transform also in test
                A.Resize(self.H, self.W),
                A.Normalize(mean=(0.4834, 0.4901, 0.4502), std=(0.2140, 0.1977, 0.1918)),
                ToTensorV2(),
            ])

        self._init_dataset()

    def __len__(self):
        return self.len_ds

    def __getitem__(self, idx):
        img = cv2.imread(self.fimgs[idx]); img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        lab_str = self.labels[idx]
        img = self.transform(image=img)["image"]
        lab_id = int(self.lab2id.transform([lab_str])[0])     # 0..C-1
        return img, torch.as_tensor(lab_id, dtype=torch.long)

    def _init_dataset(self):
        if self._mode == "train":
            path2csv = self.fdir_cfg.ucmerced_train_csv
        else:
            path2csv = self.fdir_cfg.ucmerced_test_csv
        if not os.path.exists(path2csv):
            get_info_ucmerced(self.fdir_cfg)

        df = pd.read_csv(path2csv, sep="\t", header=0, names=self.fdir_cfg.ucmerced_columns).dropna()
        self.fimgs = df["img"].tolist()
        self.labels = df["label"].tolist()
        self.len_ds = len(self.fimgs)

        # --- sanity: all labels must be known to encoder
        unknown = sorted(set(self.labels) - set(self.lab2id.classes_))
        if unknown:
            raise ValueError(f"Unknown labels in split={self._mode}: {unknown}")



def test():
    from src.conf.base_conf import get_fdir_cfg, get_inputval_cfg
    from src.utils.utils_file_dir import get_proj_dir
    from torch.utils.data import DataLoader

    proj_dir = get_proj_dir()
    path2cfg = fr'{get_proj_dir()}in/config_files/'
    fdir_conf = get_fdir_cfg(path2cfg)
    input_conf = get_inputval_cfg(path2cfg)

    ds_test = UCMercedDataset('test', input_conf, fdir_conf,  )
    dl_test = DataLoader(ds_test, batch_size=4, shuffle=True, num_workers=1)

    mean, std = get_mean_std(dl_test)
    print(mean)
    print(std)
    '''for idx, batch in enumerate(dl_train):
        img, label = batch
        print(label)'''


if __name__ == '__main__':
    test()



