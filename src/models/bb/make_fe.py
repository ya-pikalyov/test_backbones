'''
format nn from classification task of ImageNet to feature extractors for new task
'''

import torch
import torch.nn as nn
from src.models.bb.load_models import load_models
from src.utils.utils_file_dir import get_proj_dir
from src.conf.nn_conf import get_nn_cfg
from functools import partial

from src.utils.utils_nn import autopad

class MLP(nn.Module): #Вернуть
    """ MLP classification head
    """
    def __init__(self, dim, num_classes=1000, mlp_ratio=3, act_layer=nn.GELU,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6), drop=0.2, bias=True, use_pooling=False,
                 use_ext=False, model_ext=None):
        super().__init__()
        self.use_ext = use_ext
        self.model_ext = model_ext
        self.use_pooling = use_pooling
        hidden_features = int(mlp_ratio * dim)
        self.fc1 = nn.Linear(dim, hidden_features, bias=bias)
        self.act = act_layer()
        self.norm = norm_layer(hidden_features)
        self.fc2 = nn.Linear(hidden_features, num_classes, bias=bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        # print(x.shape)
        if self.use_pooling:
            x = x.mean((2, 3)) # global average pooling
        if self.use_ext:
            #x = x.unsqueeze(0)
            #x = x.transpose((2, 0, 1))
            #x = torch.randn(32, 3, 224, 224).to('cuda')
            x = self.model_ext.encode_image(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.norm(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


def set_parameter_requires_grad_old(model, feature_extracting):
    if feature_extracting:
        for param in model.parameters():
            param.requires_grad = False

def set_parameter_requires_grad(model):
    #if feature_extracting:
    for name, param in model.named_parameters():
        if name.find('model_ext'):
            param.requires_grad = False
        else:
            param.requires_grad = True


def make_class_layer(num_ftrs, num_class, drop_rate=0.2):
    return nn.Sequential(nn.Linear(num_ftrs, num_class), nn.Dropout(drop_rate), )


def get_num_feats(model_name, model_ft, input_tensor):
    res = ext_features(model_name, model_ft, input_tensor)
    num_feats = res.shape[-1]
    return num_feats

def ext_features(model_ft, input_tensor):
    model_ft.head = nn.Identity()
    temp = model_ft(input_tensor)
    res = temp.mean((2,3), keepdim=False)
    #t_max = temp.amax((2,3), keepdim=False)
    #print(t_max.shape)
    #res = torch.cat((t_avg, t_max), -1)
    return res


def make_fe_from_classification_model(model_name, model_ft, num_class, drop_rate=0.2):
    """
    :param model_name:
    :param model_ft:
    :param num_class:
    :return:
    """

    if model_name == 'coca':
        num_ftrs = 768
        model_ft = MLP(num_ftrs, num_class, drop=drop_rate, use_pooling=False,
                       use_ext=True, model_ext=model_ft)
        set_parameter_requires_grad(model_ft)
        a = 0

    elif model_name == 'inception_next_tiny' or model_name == 'inception_next_base_384':
        num_ftrs = model_ft.num_features
        model_ft.head = MLP(num_ftrs, num_class, drop=drop_rate, use_pooling=True)
    elif model_name == 'edgenext_xx_small_bn_hs' or model_name == 'edgenext_small_usi':
        #set_parameter_requires_grad(model_ft, feat_ext)
        num_ftrs = model_ft.head.in_features
        model_ft.head = MLP(num_ftrs, num_class, drop=drop_rate, use_pooling=False)
    elif model_name == 'stripnet':
        num_ftrs = 512
        model_ft.head = MLP(num_ftrs, num_class, drop=drop_rate, use_pooling=True)

    return model_ft


def test():
    from src.utils.utils_img import tensor_from_img
    num_class = 10
    path2cfg = fr'{get_proj_dir()}in/config_files/'
    nn_conf = get_nn_cfg(path2cfg)
    device = nn_conf.device
    model = load_models(nn_conf).to(device)
    print(model)
    model.eval()
    img_tensor = torch.rand((16, 3, 224, 224))
    img_tensor = img_tensor.to(device)
    #print(img_tensor.shape)
    #res = ext_features(model, img_tensor)
    #res = model(img_tensor)
    #print(res.shape)
    #print(res)
    model = make_fe_from_classification_model(nn_conf.model_name, model, num_class)
    a = 0
    model.to('cuda')

    res = model(img_tensor)
    print(res)




if __name__ == "__main__":
    test()