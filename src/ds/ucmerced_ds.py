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


'''
@delayed
def stratified_split_partition(df, test_size=0.2, seed=42):

    train_parts, test_parts = [], []
    for label, group in df.groupby("label"):
        tr, te = train_test_split(group, test_size=test_size, random_state=seed, shuffle=True)
        train_parts.append(tr)
        test_parts.append(te)
    return pd.concat(train_parts), pd.concat(test_parts)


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
'''

def get_info_ucmerced(file_dir_config, test_size=0.2, seed=42):
    img_root = Path(file_dir_config.PATH2UCMERCED) / "Images"
    records = []

    for class_dir in sorted(img_root.iterdir()):
        if class_dir.is_dir():
            label = class_dir.name
            images = list(class_dir.glob("*.tif")) + list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
            records += [(str(p), label) for p in images]

    df = pd.DataFrame(records, columns=file_dir_config.ucmerced_columns)
    print(f"Collected {len(df)} images across {df['label'].nunique()} classes.")

    train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed, shuffle=True)

    train_df.to_csv(file_dir_config.ucmerced_train_csv, sep="\t", index=False, columns=file_dir_config.ucmerced_columns)
    test_df.to_csv(file_dir_config.ucmerced_test_csv, sep="\t", index=False, columns=file_dir_config.ucmerced_columns)
    print(f"Saved train={len(train_df)}, test={len(test_df)} samples.")


@torch.no_grad()
def get_mean_std(loader):
    channel_sum = None
    channel_sq_sum = None
    n_pixels = 0  # total pixels per channel

    for data, _ in loader:
        #print(data)
        # to float
        if not torch.is_floating_point(data):
            data = data.float()
        # scale to [0,1] if coming as 0..255
        if data.max() > 1.0:
            data = data / 255.0

        b, c, h, w = data.shape
        pixels = b * h * w

        s  = data.sum(dim=(0, 2, 3))                # shape [C]
        s2 = (data ** 2).sum(dim=(0, 2, 3))         # shape [C]

        if channel_sum is None:
            channel_sum   = s.double()
            channel_sq_sum = s2.double()
        else:
            channel_sum   += s.double()
            channel_sq_sum += s2.double()

        n_pixels += pixels

    mean = channel_sum / n_pixels
    std  = torch.sqrt(channel_sq_sum / n_pixels - mean ** 2)
    return mean.float(), std.float()

# --- New helper: get class list once from folders ---
def get_ucmerced_classes(root_images_dir: Path):
    # e.g. .../UCMerced_LandUse/Images/<class>/
    return sorted([p.name for p in root_images_dir.iterdir() if p.is_dir()])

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
            self.transform = A.Compose([
                                A.RandomResizedCrop(size=(self.H, self.W), scale=(0.6, 1.0), ratio=(0.8, 1.2)),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=25, p=0.7),
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(0.3, 0.3, p=0.7),
    A.HueSaturationValue(10, 15, 10, p=0.5),
    A.OneOf([
        A.GaussianBlur(3, p=0.2),
        A.MotionBlur(3, p=0.2),
        A.ISONoise(p=0.1)
    ], p=0.3),

    A.CoarseDropout(
                max_holes=4,
                max_height=self.H // 10,
                max_width=self.W // 10,
                min_holes=1,
                min_height=self.H // 20,
                min_width=self.W // 20,
                fill_value=0,
                p=0.5,
            ),

    A.Normalize(mean=(0.4796, 0.4837, 0.4467), std=(0.2184, 0.2031, 0.1966)),
    ToTensorV2(),
])

        else:
            self.H, self.W = input_cfg.height_test, input_cfg.width_test
            self.transform = A.Compose([                     # BUGFIX: use transform also in test
                A.Resize(self.H, self.W),
                A.Normalize(mean=(0.4796, 0.4837, 0.4467), std=(0.2184, 0.2031, 0.1966)),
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

    ds_train = UCMercedDataset('train', input_conf, fdir_conf,  )
    dl_train = DataLoader(ds_train, batch_size=4, shuffle=True, num_workers=1)

    mean, std = get_mean_std(dl_train)
    print(mean)
    print(std)
    '''for idx, batch in enumerate(dl_train):
        img, label = batch
        print(label)'''



if __name__ == '__main__':
    test()



