import torch.nn as nn
from src.models.bb.stripnet.dcn.hybrid.stripnet_blocks_hybrid import StripDeformHybrid

class StripNetHybrid(nn.Module):
    def __init__(self, in_ch=3, num_blocks=[2, 2, 4, 2], base_ch=64):
        super().__init__()
        self.stem = nn.Conv2d(in_ch, base_ch, 3, stride=2, padding=1)

        ch = base_ch
        self.stages = nn.ModuleList()
        for i, n_blocks in enumerate(num_blocks):
            stage = []
            for _ in range(n_blocks):
                stage.append(StripDeformHybrid(ch, ch))
            self.stages.append(nn.Sequential(*stage))
            if i != len(num_blocks) - 1:
                self.stages.append(nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1))
                ch *= 2

    def forward(self, x):
        x = self.stem(x)
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats


def test():
    from src.utils.utils_nn import count_params_flops_thop
    model = StripNetHybrid()
    count_params_flops_thop(model, input_size=(1, 3, 384, 384))

"""
from src.utils.utils_nn import count_params_flops_fvcore

count_params_flops_fvcore(StripNetHybrid(), input_size=(1, 3, 384, 384))

import torch

def count_params(m): return sum(p.numel() for p in m.parameters() if p.requires_grad)


for H, W in [(224, 224), (384, 384)]:
    x = torch.randn(1, 3, H, W)
    _ = StripNetHybrid().eval()(x)
    print(H, W, count_params(StripNetHybrid()))
"""

if __name__ == '__main__':
    test()