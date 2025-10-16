import random
import gc
import sys
import ctypes
import numpy as np
import torch

def random_seed(seed=42, rank=0):
    """
    :param seed:
    :param rank:
    :return:
    """
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)

def enable_tf32():
    # This enables tf32 on Ampere GPUs which is only 8% slower than float16 and almost as accurate as float32
    # This was a default in pytorch until 1.12
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

def clear_memory():
    # clear memory
    gc.collect()
    torch.cuda.empty_cache()
    if sys.platform == "linux" or sys.platform == "linux2":
        # linux
        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim(0)

def get_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


if __name__ == "__main__":
    pass