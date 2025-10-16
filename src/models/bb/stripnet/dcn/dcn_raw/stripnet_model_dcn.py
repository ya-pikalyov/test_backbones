import torch
import torch.nn as nn
from src.models.bb.stripnet.cnn.stripnet_blocks import OverlapPatchEmbed
from src.models.bb.stripnet.dcn.dcn_raw.stripnet_blocks_dcn import DCNBlock

class StripNetDCN(nn.Module):
    def __init__(self, img_size=224, in_chans=3,
                 embed_dims=[64, 128, 256, 512],
                 depths=[3, 4, 6, 3]):
        super().__init__()
        self.num_stages = len(embed_dims)
        self.embed_dims = embed_dims

        for i in range(self.num_stages):
            patch_embed = OverlapPatchEmbed(
                img_size=img_size if i == 0 else img_size // (2 ** (i + 1)),
                patch_size=7 if i == 0 else 3,
                stride=4 if i == 0 else 2,
                in_chans=in_chans if i == 0 else self.embed_dims[i - 1],
                embed_dim=self.embed_dims[i]
            )

            block = nn.ModuleList([DCNBlock(
                in_ch=self.embed_dims[i],
                out_ch=self.embed_dims[i]) for _ in range(depths[i])])

            setattr(self, f"patch_embed{i + 1}", patch_embed)
            setattr(self, f"block{i + 1}", block)

    def forward_features(self, x):
        outs = []
        for i in range(self.num_stages):
            patch_embed = getattr(self, f"patch_embed{i + 1}")
            block = getattr(self, f"block{i + 1}")
            x, H, W = patch_embed(x)
            for blk in block:
                x = blk(x)
            outs.append(x)
        return outs

    def forward(self, x):
        return self.forward_features(x)

def get_stripnet_dcn_small():
    return StripNetDCN(
        img_size=224, in_chans=3,
        embed_dims=[64, 128, 320, 512],
        depths=[2, 2, 4, 2]
    )

def get_stripnet_dcn_tiny():
    return StripNetDCN(
        img_size=224, in_chans=3,
        embed_dims=[32, 64, 160, 256],
        depths=[3, 3, 5, 2]
    )

def get_stripnet_dcn_tiny_tiny():
    return StripNetDCN(
        img_size=224, in_chans=3,
        embed_dims=[16, 32, 80, 128],
        depths=[3, 3, 5, 2]
    )


if __name__ == '__main__':

    model = get_stripnet_dcn_small().cuda()
    #x = torch.randn(1, 3, 224, 224).cuda()
    #outs = model(x)
    #for o in outs:
    #    print(o.shape)
    from src.utils.utils_nn import count_params_flops_thop
    count_params_flops_thop(model, input_size=(1, 3, 384, 384))
