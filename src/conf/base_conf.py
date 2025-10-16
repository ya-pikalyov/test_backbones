# -*- coding: utf-8 -*-

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

# there is configs for different setups:
# 1) working with directory path; 2) input contsnts declaration; 3)  and logger object
# here we also reading input for structures from gin files and filling it

import coloredlogs, logging
import gin
import os
from pathlib import Path
from src.utils.utils_file_dir import get_proj_dir


@gin.configurable
class FilesDirsInfo():
    """
    data structure to hold file names and folders
    Args:
        path2data:
    """
    def __init__(self, path2data=None, proj_name=None):
        self.path2data: str = path2data
        self.path2maindir = get_proj_dir()  # get path to project

        ####
        self.PATH2UCMERCED = f'{path2data}UCMerced_LandUse//'  # p
        self.ucmerced_test_csv = f'{self.PATH2UCMERCED}test.csv'
        self.ucmerced_train_csv = f'{self.PATH2UCMERCED}train.csv'

        self.ucmerced_columns = ['img', 'label', ]










@gin.configurable
class InputValuesInfo():
    """
    data structure to hold information about constants values
    """
    def __init__(self, num_channels, height_train, width_train, height_test, width_test,
                 mean_val_ucmerced=[0.5, 0.5, 0.5], std_val_ucmerced=[0.5, 0.5, 0.5],
                 is_imagenet_bb=True, fill_crop=False, use_aug=True,
                 ds_name='visloc'):
        self.num_channels = num_channels
        self.height_train = height_train
        self.width_train = width_train
        self.height_test = height_test
        self.width_test = width_test
        self.is_imagenet_bb = is_imagenet_bb
        self.fill_crop = fill_crop
        self.use_aug = use_aug
        #
        self.ds_name = ds_name
        # object net, since we will use pretrained imagenet model
        std_val_imagenet = [0.229, 0.224, 0.225]
        mean_val_imagenet = [0.485, 0.456, 0.406]
        if is_imagenet_bb:
            self.mean_val = mean_val_imagenet
            self.std_val = std_val_imagenet
        else:
            self.mean_val = mean_val_ucmerced
            self.std_val = std_val_ucmerced



def get_inputval_cfg(path2cfg):
    gin_cfg = f"{path2cfg}input.gin"
    gin.parse_config_file(gin_cfg)
    input_obj = InputValuesInfo()
    return input_obj

def get_fdir_cfg(path2cfg):
    gin_cfg = f"{path2cfg}file_dir.gin"
    gin.parse_config_file(gin_cfg)
    fdir_obj = FilesDirsInfo()  #
    return fdir_obj


if __name__ == "__main__":
    pass
