#Даталоадер
#


# ObjectNet Dataset: Reanalysis and Correction
# https://github.com/aliborji/ObjectNetReanalysis


import os
import torchvision.transforms as transforms
import torch

import pandas as pd
from torchvision.io import decode_image
from tqdm import tqdm
from torch.utils.data import Dataset
from PIL import Image, ImageFile
import torchshow as ts
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from src.ds.aug.aug_f import get_train_aug
import cv2

from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)
####

from src.utils.utils_log import create_logger
from src.conf.base_conf import get_inputval_cfg
from scipy.ndimage import gaussian_filter1d
from scipy.signal.windows import triang

from sklearn.model_selection import train_test_split

# https://stackoverflow.com/questions/60584155/oserror-image-file-is-truncated
ImageFile.LOAD_TRUNCATED_IMAGES = True


torch.manual_seed(0)



def ext_info_visloc(fdir_conf):
    """

    :param fname:
    :return:
    """

    print(f'Read {fdir_conf.PATH2VISLOC}')

    arr_dirs = [f for f in os.listdir(fdir_conf.PATH2VISLOC) if os.path.isdir(f'{fdir_conf.PATH2VISLOC}//{f}')]
    arr_dirs = sorted(arr_dirs)

    df_arr = []

    for dir in arr_dirs:

        info_csv = f'{fdir_conf.PATH2VISLOC}//{dir}//{dir}.csv'
        df = pd.read_csv(info_csv, sep=',')
        df = df.assign(filename=f'{fdir_conf.PATH2VISLOC}{dir}//drone//' + df.filename)
        #print(df.head())

        df_arr.append(df)


    df_visloc = pd.concat(df_arr)

    df_train, df_test = train_test_split(df_visloc, test_size=0.25, train_size=0.75)

    df_train.to_csv(f'{fdir_conf.visloc_train_csv}', sep='\t', columns=['filename', 'height', 'Omega', 'Kappa', 'Phi1', 'Phi2'],
                    index=False)
    df_test.to_csv(f'{fdir_conf.visloc_test_csv}', sep='\t',
                    columns=['filename', 'height', 'Omega', 'Kappa', 'Phi1' ,'Phi2'],
                    index=False)

class ObjectVisLocDatasetRegression(Dataset):

    def __init__(self, mode, input_cfg, fdir_cfg):
        assert mode in ['train', 'test'], 'Parameter mode is wrong!!!'
        self._mode = mode
        self.input_cfg = input_cfg
        self.fdir_cfg = fdir_cfg
        #
        self.logger = create_logger(log_name=type(self).__name__)
        #
        self.arr_drone_height = []
        self.arr_drone_roll = []
        self.arr_drone_pitch = []
        self.arr_drone_yaw = []
        self.arr_fimgs = []

        self.transforms_aug = None
        self.transforms_wo_aug = None

        #
        if self._mode == "train":
            self.h = input_cfg.height_train
            self.w = input_cfg.width_train
            self.transform_op_train = get_train_aug
        else:
            self.h = input_cfg.height_test
            self.w = input_cfg.width_test

        #
        self.transform_op = self.init_transforms()

        self.samples = None
        self.len_ds = 0

        self._init_dataset()

    # Fast option 2: torchvision (returns tensor, convert to numpy if needed)
    def load_image_torchvision(path):
        with open(path, 'rb') as f:
            image_bytes = f.read()
        image = decode_image(torch.frombuffer(image_bytes, dtype=torch.uint8))  # Returns tensor in RGB
        return image.permute(1, 2, 0).numpy()  # Convert to numpy if needed

    @staticmethod
    def format_angles(angle):
        angle = angle + 360 if angle < 0 else angle
        return angle


    def init_transforms(self):
        if self._mode == "train":
            self.transforms_aug = self.transform_op_train(mean=self.input_cfg.mean_val, std=self.input_cfg.std_val,
                                                      H=self.h, W=self.w)

        resize = transforms.Resize((self.h, self.w))
        # to_rgb = transforms.Lambda(lambda image: image.convert('RGB'))
        self.transforms_wo_aug = transforms.Compose([transforms.ToTensor(), resize])

    def __getitem__(self, id):  # Берем объект и агментируем
        # index = index % self.data.shape[0]

        row = self.samples[id]
        img_path = row['filename']
        drone_roll, drone_pitch, drone_yaw = row['Kappa'], row['Omega'], row['Phi1']

        #
        img = Image.open(f'{img_path}')
        img = img.convert('RGB')

        if self._mode == "train":
            aug_data = self.transforms_aug(image=np.array(img), yaw=drone_yaw)
            img_tensor = aug_data["image"]
            try:
                yaw_deg_aug = aug_data["yaw"]
            except:
                yaw_deg_aug = drone_yaw
        else:
            img_tensor = self.transforms_wo_aug(img)
            yaw_deg_aug = drone_yaw
        """
        переводим в радианы
        потому что мат. ф-ции в Pythonожидают аргумент в радианах, а не в градусах.
        1 радиан ≈ 57.2958°, полный круг = 2π радиан.
        Если передать градусы напрямую в math.sin, получится неправильный результат. 
        """
        roll_deg_aug = int(self.format_angles(drone_roll))
        pitch_deg_aug = int(self.format_angles(drone_pitch))
        yaw_deg_aug = int(self.format_angles(yaw_deg_aug))

        # yaw_rad = math.radians(yaw_deg_aug)
        # берём косинус и синус для угла
        target_vec = torch.tensor([roll_deg_aug, pitch_deg_aug, yaw_deg_aug], dtype=torch.float32)
        return img_tensor, target_vec


    def __len__(self):
        return self.len_ds

    @staticmethod
    def convert_angles_to_radians(df: pd.DataFrame, angle_cols: list[str]) -> pd.DataFrame:
        """
        Converts specified angle columns in degrees to radians using PyTorch.

        Args:
            df (pd.DataFrame): Input DataFrame containing angle columns in degrees.
            angle_cols (list[str]): List of column names to convert.

        Returns:
            pd.DataFrame: Modified DataFrame with angle values in radians.
        """
        # Iterate through each specified angle column
        for col in angle_cols:
            if col in df.columns:
                # Convert column to a torch tensor, transform degrees to radians, and back to numpy
                df[col] = torch.deg2rad(torch.tensor(df[col].values, dtype=torch.float32)).numpy()
            else:
                raise ValueError(f"Column '{col}' not found in DataFrame.")

        return df

    def floats2tensors(self, values):
        value_ids = torch.as_tensor(values, dtype=torch.float32)
        #value_ids = value_ids.view(value_ids.size(0), value_ids.size(-1))
        return value_ids

    def show_image(self, index):
        """
        displays the image
        """
        image, target = self.__getitem__(index)
        ts.show(image)
        ts.save(image, path='1.png')

    def _init_dataset(self):
        if self._mode == 'train':
            if not os.path.exists(self.fdir_cfg.visloc_train_csv):
                ext_info_visloc(self.fdir_cfg)
            path2csv = self.fdir_cfg.visloc_train_csv
        elif self._mode == 'test':
            if not os.path.exists(self.fdir_cfg.visloc_test_csv):
                ext_info_visloc(self.fdir_cfg)
            path2csv = self.fdir_cfg.visloc_test_csv

        # columns=['filename', 'height', 'Omega', 'Kappa', 'Phi1', 'Phi2']

        self.logger.info(f'Loading csv {self._mode} data ')
        df = pd.read_csv(path2csv, sep="\t", header=0, names=self.fdir_cfg.visloc_columns)
        df.dropna(inplace=True)

        self.len_ds = df.shape[0]

        #self.arr_fimgs = df['filename'].values.tolist()
        #df.drop('filename', axis=1, inplace=True)
        #df.drop('height', axis=1, inplace=True)
        #df.drop('Omega', axis=1, inplace=True)
        #df.drop('Kappa', axis=1, inplace=True)
        #df.drop('Phi1', axis=1, inplace=True)
        #df.drop('Phi2', axis=1, inplace=True)

        #
        #self.arr_drone_yaw = df['drone_yaw'].values#.tolist()

        self.samples = df[['filename', 'height' , 'Kappa', 'Omega', 'Phi1']].to_dict('records')



        #
        ##self.arr_drone_height = self.scaler_h.fit_transform(self.arr_drone_height.reshape(1, -1)).reshape(-1)
        #print(self.arr_drone_height.shape)
        #self.arr_drone_roll = self.scaler_r.fit_transform(self.arr_drone_roll.reshape(1, -1)).reshape(-1)
        #self.arr_drone_pitch = self.scaler_p.fit_transform(self.arr_drone_pitch.reshape(1, -1)).reshape(-1)
        #self.arr_drone_yaw = self.scaler_y.fit_transform(self.arr_drone_yaw.reshape(1, -1)).reshape(-1)
        self.logger.info(f'Done loading {self._mode} data !')




def test():
    from src.conf.base_conf import get_fdir_cfg
    from src.utils.utils_file_dir import get_proj_dir
    from torch.utils.data import DataLoader

    proj_dir = get_proj_dir()
    path2cfg = fr'{get_proj_dir()}in/config_files/'
    fdir_conf = get_fdir_cfg(path2cfg)
    input_conf = get_inputval_cfg(path2cfg)



    ds_train = ObjectVisLocDatasetRegression(mode='train', fdir_cfg=fdir_conf, input_cfg=input_conf)
    #
    train_dl = DataLoader(ds_train, batch_size=4, shuffle=True,
                               num_workers=4, pin_memory=False, drop_last=True,
                               persistent_workers=False)

    #for img_t, regr_t in train_dl:
    #    print(img_t.shape)
    #    print(regr_t.shape)

    mean, std = get_mean_std(train_dl)
    print(mean, std)


if __name__ == '__main__':
    test()



