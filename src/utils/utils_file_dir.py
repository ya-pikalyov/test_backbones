# -*- coding: utf-8 -*-

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

from pathlib import Path
import sys, os
from natsort import natsorted
from sklearn.model_selection import train_test_split
import pandas as pd
import shutil


def get_subdirs(folder):
    return [ f.path for f in os.scandir(folder) if f.is_dir() ]


def delete_non_empty_folder(fdir):
    shutil.rmtree(fdir, ignore_errors=True)

def del_empty_folders(fpath):
    """
    del empty folder
    :param fpath:
    :return:
    """
    for fpath in get_subdirs(fpath):
        if len(os.listdir(fpath)) == 0: # Check if the folder is empty
            print(f'Remove {fpath}')
            shutil.rmtree(fpath) # If so, delete it

def convert_size_to_mb(size_bytes):
    """"""
    if size_bytes == 0:
        return 0
    else:
        return size_bytes / 1e6

def get_size_bytes(arr):
    """"""
    return sys.getsizeof(arr)


def check_file_exist(path):
    return os.path.isfile(path)

def get_files(path_dir, format=('wav')):
    """
    function tp get array of files with some format
    Args:
	    path_dir: str: path to directory
	    format: format of file
	Returns:
	    arr: sorted array of files
	"""
    arr = []
    p_opf = Path(path_dir)
    if (p_opf.is_dir() == True and len(os.listdir(path_dir)) > 0):
        for root, dirs, files in os.walk(path_dir):
            for i in files:
                if i.endswith(format):
                    arr.append(root + '/' + i)
    return natsorted(arr)

def create_dir_tree(arr_dirs):
    # create dir trees if absent
    for dir in arr_dirs:
        if not Path(dir).is_dir():
            Path(dir).mkdir(parents=True, exist_ok=True)

def get_proj_dir(name_proj=None):
    """
    func which allow to get initial dir of project by name
    name_proj : name of project
    :return:
    """
    '''dir_ = os.path.dirname(os.path.realpath(__file__))

    split_dir = dir_.split('/')

    k = 0
    for i, d in enumerate(split_dir):
        if d == name_proj:
            k = i

    dir_name = '/'.join(split_dir[:k + 1]) + '/'
    return dir_name'''
    return os.path.dirname(os.path.abspath(__file__)).split('src')[0]



def split_stratified_into_train_val_test(df_input, stratify_colname='y',
                                         frac_train=0.8, frac_val=0.05, frac_test=0.15,
                                         random_state=None):
    '''
    Splits a Pandas dataframe into three subsets (train, val, and test)
    following fractional ratios provided by the user, where each subset is
    stratified by the values in a specific column (that is, each subset has
    the same relative frequency of the values in the column). It performs this
    splitting by running train_test_split() twice.

    Parameters
    ----------
    df_input : Pandas dataframe
        Input dataframe to be split.
    stratify_colname : str
        The name of the column that will be used for stratification. Usually
        this column would be for the label.
    frac_train : float
    frac_val   : float
    frac_test  : float
        The ratios with which the dataframe will be split into train, val, and
        test data. The values should be expressed as float fractions and should
        sum to 1.0.
    random_state : int, None, or RandomStateInstance
        Value to be passed to train_test_split().

    Returns
    -------
    df_train, df_val, df_test :
        Dataframes containing the three splits.
    '''

    if frac_train + frac_val + frac_test != 1.0:
        raise ValueError('fractions %f, %f, %f do not add up to 1.0' % \
                         (frac_train, frac_val, frac_test))

    if stratify_colname not in df_input.columns:
        raise ValueError('%s is not a column in the dataframe' % (stratify_colname))

    X = df_input # Contains all columns.
    y = df_input[[stratify_colname]] # Dataframe of just the column on which to stratify.
    # Split original dataframe into train and temp dataframes.
    df_train, df_temp, y_train, y_temp = train_test_split(X,
                                                          y,
                                                          stratify=y,
                                                          test_size=(1.0 - frac_train),
                                                          random_state=random_state)

    # Split the temp dataframe into val and test dataframes.
    relative_frac_test = frac_test / (frac_val + frac_test)
    df_val, df_test, y_val, y_test = train_test_split(df_temp,
                                                      y_temp,
                                                      stratify=y_temp,
                                                      test_size=relative_frac_test,
                                                      random_state=random_state)

    assert len(df_input) == len(df_train) + len(df_val) + len(df_test)

    return df_train, df_val, df_test

if __name__ == "__main__":
    pass