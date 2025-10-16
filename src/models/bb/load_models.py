"""
Load pretrained models
"""

import torch
from src.utils.utils_file_dir import get_proj_dir
from src.conf.nn_conf import get_nn_cfg

from src.models.bb.stripnet.cnn.stripnet_model import get_stripnet_small, get_stripnet_tiny


def load_weights_from_ckpt(nn_conf, model_ft ):
    """
    :param model_name:
    :param model_ft:
    :param device:
    :return:
    """

    device=torch.device(nn_conf.device)
    proj_dir = get_proj_dir()
    path2ckpt_model = f'{proj_dir}{nn_conf.path2ckpt}{nn_conf.model_name}.pth'
    try:
        ckpt = torch.load(path2ckpt_model, map_location=device, weights_only=True)
    except:
        return model_ft
    state_dict = None
    if type(ckpt) == dict:
        if 'model' in ckpt.keys():
            state_dict = ckpt['model']
        elif 'state_dict' in ckpt.keys():
            state_dict = ckpt['state_dict']
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    try:
        model_ft.load_state_dict(state_dict)
    except:
        missing_keys, unexpected_keys = model_ft.load_state_dict(torch.load(path2ckpt_model), False)
    return model_ft

def load_models(nn_conf):
    """
    :param model_name:
    :return:
    """
    print(nn_conf.model_name)

    if nn_conf.model_name == 'stripnet_small':
        model_ft = get_stripnet_small()
        model_ft = load_weights_from_ckpt(nn_conf, model_ft)
    elif nn_conf.model_name == 'stripnet_tiny':
        model_ft = get_stripnet_tiny()
        model_ft = load_weights_from_ckpt(nn_conf, model_ft)
    return model_ft

def test1():
    path2cfg = fr'{get_proj_dir()}in/config_files/'
    nn_conf = get_nn_cfg(path2cfg)
    device = nn_conf.device
    model = load_models(nn_conf).to(device)
    print(model)
    tensor = torch.rand((2, 3, 224, 224)).to(device)
    res = model.forward_features(tensor)
    print(res)
    del model
    print(res.shape)

if __name__ == "__main__":
    test1()





