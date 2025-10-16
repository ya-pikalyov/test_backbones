

# -*- coding: utf-8 -*-

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function


# config for current NN-mdel
import gin



@gin.configurable
class NNConfig(object):
    """Configuration for `AlbertModel`.

    The default settings match the configuration of model `albert_xxlarge`.
    """
    def __init__(self,
                 att_size=1024,
                 k_sizes=[8, 4, 2, 1],
                 dropout_rate=0.1,
                 layer_norm_eps=1e-12,
                 hidden_act="gelu",
                 use_scale_norm = False,
                 scale=True,
                 use_adasoftmax=True,
                 model_name='', path2ckpt='',
                 device='cuda',
                 num_classes=1):
        """
        Args:

          hidden_act: non-linear activation function ( "gelu", "gelu_fast", "swish", "mish", "beta_mish")
          dropout_rate: dropout ratio for the attention probabilities
          layer_norm_eps: ratio for normalization layer
          scale: use scaling in attention layer (True) or not (False)
          use_adasoftmax : use (True) adaptive softmax
          model_name :
          path2ckpt: path to weights of trained model
        """

        ##
        #input_size = 224
        self.k_sizes = k_sizes
        self.att_size = att_size
        self.dropout_rate = dropout_rate
        self.hidden_act = hidden_act
        ###
        self.use_scale_norm = use_scale_norm
        self.layer_norm_eps = layer_norm_eps
        self.scale = scale
        self.use_adasoftmax = use_adasoftmax

        self.model_name = model_name
        self.path2ckpt = path2ckpt
        self.device = device
        #
        self.num_classes = num_classes






    def __str__(self):
        pass

    def __repr__(self):
        return self.__str__()


def get_nn_cfg(path2cfg):
    gin_cfg = f"{path2cfg}nn.gin"
    gin.parse_config_file(gin_cfg)
    input_obj = NNConfig()
    return input_obj


if __name__ == "__main__":
    pass
