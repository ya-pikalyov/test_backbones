#Даталоадер
# 
import torch



# ObjectNet Dataset: Reanalysis and Correction
# https://github.com/aliborji/ObjectNetReanalysis


import json

from sklearn.utils import shuffle
from torchvision.datasets import ImageFolder
import os
from PIL import Image
from PIL import ImageOps
import torchvision.transforms as transforms
import torchvision
from pathlib import Path
import torch
from torchvision.utils import draw_bounding_boxes

import pandas as pd
import numpy as np

from tqdm import tqdm
import json
from torch.utils.data import Dataset
import copy
import dask.dataframe as dd
from sklearn.preprocessing import LabelEncoder
from PIL import Image, ImageFile
import torchshow as ts
import matplotlib.pyplot as plt
import shutil
from natsort import natsorted
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.ds.aug.aug_f import get_train_aug
import math

####

from scipy.ndimage import convolve1d

from src.utils.utils_log import create_logger
from src.utils.utils_file_dir import create_dir_tree, get_proj_dir
from src.conf.base_conf import get_fdir_cfg
from scipy.ndimage import gaussian_filter1d
from scipy.signal.windows import triang

from torchvision.transforms.functional import pil_to_tensor
from torchvision.io import decode_image

from sklearn.model_selection import train_test_split


# https://stackoverflow.com/questions/60584155/oserror-image-file-is-truncated
ImageFile.LOAD_TRUNCATED_IMAGES = True


torch.manual_seed(0)


def get_lds_kernel_window(kernel, ks, sigma):
    assert kernel in ['gaussian', 'triang', 'laplace']
    half_ks = (ks - 1) // 2
    if kernel == 'gaussian':
        base_kernel = [0.] * half_ks + [1.] + [0.] * half_ks
        kernel_window = gaussian_filter1d(base_kernel, sigma=sigma) / max(gaussian_filter1d(base_kernel, sigma=sigma))
    elif kernel == 'triang':
        kernel_window = triang(ks)
    else:
        laplace = lambda x: np.exp(-abs(x) / sigma) / (2. * sigma)
        kernel_window = list(map(laplace, np.arange(-half_ks, half_ks + 1))) / max(map(laplace, np.arange(-half_ks, half_ks + 1)))

    return kernel_window

def get_mean_std(loader):
    # var[X] = E[X**2] - E[X]**2
    channels_sum, channels_sqrd_sum, num_batches = 0, 0, 0

    for data, _ in tqdm(loader):
        channels_sum += torch.mean(data, dim=[0, 2, 3])
        channels_sqrd_sum += torch.mean(data**2, dim=[0, 2, 3])
        num_batches += 1

    mean = channels_sum / num_batches
    std = (channels_sqrd_sum / num_batches - mean**2) ** 0.5

    return mean, std


class ObjectUAV():
    def __init__(self, fdir_conf, use_class_angle):


        self.conf = fdir_conf

        self.use_class_angle = use_class_angle


    def ext_info(self, fname):
        """

        :param fname:
        :return:
        """

        print(f'Read {fname}')
        with open(fname, 'r') as file:
            data = json.load(file)

        if self.use_class_angle:
            self.ext_info_class_angle(data, fname)
        else:
            self.ext_all_drone_meta(data, fname)

    def ext_all_drone_meta(self, data, fname):

        drone_height, drone_roll, drone_pitch, drone_yaw, img_name = None, None, None, None, None
        arr_drone_height, arr_drone_roll, arr_drone_pitch, arr_drone_yaw, arr_img_name = [], [], [], [], []


        if not os.path.exists(f'{fname[:-5]}_drone_meta.csv'):
            for d in data:
                img_name = d['drone_img_name']

                arr_img_name.append(img_name)
                #
                drone_height = f"{d['drone_metadata']['height']:.2f}"
                drone_roll = f"{d['drone_metadata']['drone_roll']:.2f}"
                drone_pitch = f"{d['drone_metadata']['drone_pitch']:.2f}"
                drone_yaw = f"{d['drone_metadata']['drone_yaw']:.2f}"
                arr_drone_height.append(drone_height)
                arr_drone_roll.append(drone_roll)
                arr_drone_pitch.append(drone_pitch)
                arr_drone_yaw.append(drone_yaw)


            dict_data = {'img_name': arr_img_name,
                         'drone_height' : arr_drone_height,
                         'drone_yaw': arr_drone_yaw,
                         'drone_roll': arr_drone_roll,
                         'drone_pitch': arr_drone_pitch,}

            df_class_angle = pd.DataFrame(data=dict_data)
            print('Write to dataframe!')
            df_class_angle.to_csv(f'{fname[:-5]}_drone_meta.csv', sep='\t',
                                  columns=['img_name', 'drone_height', 'drone_yaw', 'drone_roll', 'drone_pitch'],
                                  index=False)



    def ext_info_class_angle(self, data, fname):
        """
        :param data:
        extract angle as class_m angle
        """

        arr_drone_yaw = []
        arr_img_name = []
        if not os.path.exists(f'{fname[:-5]}_class_angle.csv'):
            for d in data:
                img_name = d['drone_img_name']
                arr_img_name.append(img_name)
                drone_yaw = d['drone_metadata']['drone_yaw']
                #
                if 90 >= drone_yaw >= 0:
                    drone_yaw = 0
                elif 180 >= drone_yaw >= 90:
                    drone_yaw = 1
                elif -90 <= drone_yaw < 0:
                    drone_yaw = 2
                else:
                    drone_yaw = 3
                #
                arr_drone_yaw.append(drone_yaw)


            df_class_angle = pd.DataFrame(data={'img_name': arr_img_name, 'drone_yaw': arr_drone_yaw})
            print('Write to dataframe!')
            df_class_angle.to_csv(f'{fname[:-4]}_class_angle.csv', sep='\t', columns=['img_name', 'drone_yaw'],
                                  index=False)

    def main(self):
        """
        :return:
        """
        arr_f = [self.conf.gtauav_train_json, self.conf.gtauav_test_json]
        for fname in arr_f:
            if not os.path.exists(f'{fname[:-4]}csv'):
                self.ext_info(fname)


def wrap_rad(a):
    # map any radians to (-pi, pi]
    return (a + np.pi) % (2*np.pi) - np.pi

def deg2vec(deg):
    rad = np.deg2rad(deg)
    return np.array([np.cos(rad), np.sin(rad)], dtype=np.float32)


class ObjectUAVDatasetRegression(Dataset):

    def __init__(self, mode, input_cfg, fdir_cfg):
        assert mode in ['train', 'test'], 'Parameter mode is wrong!!!'
        self._mode = mode
        self.input_cfg = input_cfg
        self.fdir_cfg = fdir_cfg
        #
        self.logger = create_logger(log_name=type(self).__name__)
        #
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

        self._init_dataset()

    @staticmethod
    def format_angles(angle):
        angle = angle + 360 if angle < 0 else angle
        return angle

    def init_transforms(self):
        if self._mode == "train":
            self.transforms_aug = self.transform_op_train(mean=self.input_cfg.mean_val, std=self.input_cfg.std_val,
                                                      H=self.h, W=self.w)

        normalize = transforms.Normalize(mean=self.input_cfg.mean_val, std=self.input_cfg.std_val)
        resize = transforms.Resize((self.h, self.w))
        # to_rgb = transforms.Lambda(lambda image: image.convert('RGB'))
        self.transforms_wo_aug = transforms.Compose([transforms.ToTensor(), normalize, resize])

    def __getitem__(self, id):  # Берем объект и агментируем

        #index = index % self.data.shape[0]

        img_path = self.arr_fimgs[id]
        #
        drone_roll = self.arr_drone_roll[id]
        drone_pitch = self.arr_drone_pitch[id]
        drone_yaw = self.arr_drone_yaw[id]

        #
        img = Image.open(f'{self.fdir_cfg.PATH2GTAUAV_IMGS}/{img_path}')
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

        #yaw_rad = math.radians(yaw_deg_aug)
        # берём косинус и синус для угла
        target_vec = torch.tensor([roll_deg_aug, pitch_deg_aug, yaw_deg_aug], dtype=torch.float32)
        return img_tensor, target_vec

    def __len__(self):
        return len(self.arr_fimgs)

    def show_image(self, index):
        """
        displays the image
        """
        image, target = self.__getitem__(index)
        ts.show(image)
        ts.save(image, path='1.png')

    def _init_dataset(self):
        if self._mode == 'train':
            path2csv = self.fdir_cfg.gtauav_train_new_csv
        elif self._mode == 'test':
            path2csv = self.fdir_cfg.gtauav_test_new_csv

        self.logger.info(f'Loading csv {self._mode} data ')
        df = pd.read_csv(path2csv, sep="\t", header=0, names=self.fdir_cfg.gtauav_columns)
        df.dropna(inplace=True)
        self.arr_fimgs = df['img_name'].values.tolist()
        df.drop('img_name', axis=1, inplace=True)
        df.drop('drone_height', axis=1, inplace=True)
        #df.drop('drone_roll', axis=1, inplace=True)
        #df.drop('drone_pitch', axis=1, inplace=True)
        #df.drop('drone_yaw', axis=1, inplace=True)
        self.arr_drone_roll = df['drone_roll'].values  # .tolist()
        self.arr_drone_pitch = df['drone_pitch'].values
        self.arr_drone_yaw = df['drone_yaw'].values#.tolist()
        self.logger.info(f'Done loading {self._mode} data !')

def test_regres():
    from src.conf.base_conf import get_fdir_cfg, get_inputval_cfg
    path2cfg = fr'{get_proj_dir()}in/config_files/'
    fdir_conf = get_fdir_cfg(path2cfg)
    input_conf = get_inputval_cfg(path2cfg)

    from torch.utils.data import DataLoader

    uav_ds = ObjectUAVDatasetRegression(fdir_cfg=fdir_conf, input_cfg=input_conf, mode="train")
    dl = DataLoader(uav_ds, batch_size=8, shuffle=False, num_workers=6, pin_memory=True)
    for i in range(10):
        for i in dl:
            img_b, x = i
            print(x)
            print(img_b.shape)


def get_metadata_gta_uav():
    from src.conf.base_conf import get_fdir_cfg
    from src.utils.utils_file_dir import get_proj_dir

    proj_dir = get_proj_dir()
    path2cfg = fr'{get_proj_dir()}in/config_files/'
    fdir_conf = get_fdir_cfg(path2cfg)
    obj_uab = ObjectUAV(fdir_conf=fdir_conf, use_class_angle=True)
    obj_uab.main()

def merge_test_to_train(coef=0.7):
    """"""
    from src.conf.base_conf import get_fdir_cfg
    from src.utils.utils_file_dir import get_proj_dir
    from sklearn.utils import shuffle
    #
    proj_dir = get_proj_dir()
    path2cfg = fr'{get_proj_dir()}in/config_files/'
    fdir_cfg = get_fdir_cfg(path2cfg)
    #
    train_csv = fdir_cfg.gtauav_train_csv
    test_csv = fdir_cfg.gtauav_test_csv
    #
    test_df = pd.read_csv(test_csv, sep="\t", header=0, names=fdir_cfg.gtauav_columns)
    train_df = pd.read_csv(train_csv, sep="\t", header=0, names=fdir_cfg.gtauav_columns)

    merged_df = pd.concat([test_df, train_df], ignore_index=True, sort=False)

    new_train_df, new_test_df = train_test_split(merged_df, test_size=0.25)


    new_train_df.to_csv(fdir_cfg.gtauav_train_new_csv, sep='\t',
                    columns=['img_name', 'drone_height', 'drone_yaw', 'drone_roll', 'drone_pitch'],
                    index=False)
    #
    new_test_df.to_csv(fdir_cfg.gtauav_test_new_csv, sep='\t',
                       columns=['img_name', 'drone_height', 'drone_yaw', 'drone_roll', 'drone_pitch'],
                       index=False)


def get_info():
    from src.conf.base_conf import get_fdir_cfg
    from src.utils.utils_file_dir import get_proj_dir
    from sklearn.utils import shuffle
    #
    proj_dir = get_proj_dir()
    path2cfg = fr'{get_proj_dir()}in/config_files/'
    fdir_cfg = get_fdir_cfg(path2cfg)
    #
    train_csv = fdir_cfg.gtauav_train_new_csv
    test_csv = fdir_cfg.gtauav_test_new_csv
    #
    test_df = pd.read_csv(test_csv, sep="\t", header=0, names=fdir_cfg.gtauav_columns)
    train_df = pd.read_csv(train_csv, sep="\t", header=0, names=fdir_cfg.gtauav_columns)

    print(test_df.info(verbose=True))
    print(train_df.info(verbose=True))



if __name__ == "__main__":
    test_regres()