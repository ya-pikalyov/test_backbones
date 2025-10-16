import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import chain
###
from src.layers.conv import Conv, C3k2
from src.layers.attention.area_attention import A2C2f
from src.models.bb.stripnet.dcn.hybrid.stripnet_model_hybrid import StripNetHybrid

from src.models.bb.stripnet.cnn.stripnet_model import get_stripnet_small
from src.models.bb.stripnet.dcn.dcn_raw.stripnet_model_dcn import get_stripnet_dcn_small


class GeM2d(nn.Module):
    def __init__(self, p=3.0, eps=1e-6, out_size=1, learnable=True):
        super().__init__()
        self.eps = eps
        self.out_size = out_size  # может быть 1, (1,1), (2,2), (4,4) и т.п.
        p_tensor = torch.tensor(float(p))
        self.p = nn.Parameter(p_tensor) if learnable else p_tensor

    def forward(self, x):
        # x: (B, C, H, W)
        x = x.clamp(min=self.eps).pow(self.p)
        x = F.adaptive_avg_pool2d(x, self.out_size)
        x = x.pow(1.0 / self.p)
        return x

# === NEW: scale-balanced aggregator with attention ===
class MultiScaleAggregator(nn.Module):
    """
    Pools a feature map at several scales, balances each with 1x1 conv to a common dim,
    squeezes to vectors, applies dropout, and performs attention-weighted fusion across scales.
    """
    def __init__(self, in_ch: int, out_dim: int = 256, dropout_p: float = 0.05):
        super().__init__()
        self.out_dim = out_dim
        self.dropout = nn.Dropout(dropout_p)

        # define spatial pools
        self.pools = nn.ModuleList([
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.AdaptiveAvgPool2d((2, 2)),
            GeM2d(p=3.0, out_size=1, learnable=True),
        ])

        # 1x1 conv to balance channels for each scale
        self.scale_projs = nn.ModuleList([
            nn.Conv2d(in_ch, out_dim, kernel_size=1, bias=False),
            nn.Conv2d(in_ch, out_dim, kernel_size=1, bias=False),
            nn.Conv2d(in_ch, out_dim, kernel_size=1, bias=False),
        ])
        self.scale_norms = nn.ModuleList([
            nn.BatchNorm2d(out_dim),
            nn.BatchNorm2d(out_dim),
            nn.BatchNorm2d(out_dim),
        ])
        self.act = nn.GELU()

        # small attention over scale dimension (shared over scales)
        # takes per-scale vector [B, D] -> scalar logit; softmax over S
        self.att_fc1 = nn.Linear(out_dim, out_dim // 2)
        self.att_fc2 = nn.Linear(out_dim // 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]
        returns a single fused vector: [B, D]
        """
        vecs = []
        for pool, proj, bn in zip(self.pools, self.scale_projs, self.scale_norms):
            xi = pool(x)                         # [B, C, h, w]  h,w in {4,2,1}
            xi = self.act(bn(proj(xi)))          # [B, D, h, w]
            xi = F.adaptive_avg_pool2d(xi, 1)    # [B, D, 1, 1]
            xi = xi.flatten(1)                   # [B, D]
            xi = self.dropout(xi)                # dropout between scales (pre-fusion)
            vecs.append(xi)

        V = torch.stack(vecs, dim=1)             # [B, S, D], S = num scales
        B, S, D = V.shape

        # shared MLP to produce attention logits per scale
        att = self.att_fc2(self.act(self.att_fc1(V)))  # [B, S, 1]
        att = att.squeeze(-1)                          # [B, S]
        att = F.softmax(att, dim=1)                    # [B, S] over scales

        # weighted sum across scales
        fused = torch.einsum('bs,bsd->bd', att, V)     # [B, D]
        return fused


class FeatureFusionNeck(nn.Module):
    """
    Fuse all backbone feature maps into a single tensor.
    Each feature -> 1x1 conv → 256ch → resize to smallest (deepest) map size → concat.
    """
    def __init__(self, in_channels_list, out_ch=256):
        super().__init__()
        self.projs = nn.ModuleList([
            nn.Conv2d(ch, out_ch, kernel_size=1, bias=False) for ch in in_channels_list
        ])
        self.norms = nn.ModuleList([
            nn.BatchNorm2d(out_ch) for _ in in_channels_list
        ])
        self.act = nn.GELU()

    def forward(self, feats):
        # feats: list of [B,C,H,W] from shallow to deep
        target_size = feats[-1].shape[2:]  # use deepest feature resolution
        proj_feats = []
        for f, proj, bn in zip(feats, self.projs, self.norms):
            f_proj = self.act(bn(proj(f)))
            if f_proj.shape[2:] != target_size:
                f_proj = F.interpolate(f_proj, size=target_size, mode='bilinear', align_corners=False)
            proj_feats.append(f_proj)
        fused = torch.cat(proj_feats, dim=1)  # concat along channels
        return fused  # [B, len(in_channels)*out_ch, H, W]

class ClassHead(nn.Module):
    """MLP head for classification."""
    def __init__(self, in_dim: int, num_classes: int, p_drop: float = 0.10):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 512)
        self.n1  = nn.LayerNorm(512)
        self.act1= nn.GELU()
        self.d1  = nn.Dropout(p_drop)

        self.fc2 = nn.Linear(512, 256)
        self.n2  = nn.LayerNorm(256)
        self.act2= nn.GELU()
        self.d2  = nn.Dropout(p_drop)

        self.fc_out = nn.Linear(256, num_classes, bias=True)

    def forward(self, x):
        if x.dim() > 2:
            x = x.flatten(1)
        x = self.d1(self.act1(self.n1(self.fc1(x))))
        x = self.d2(self.act2(self.n2(self.fc2(x))))
        return self.fc_out(x)

class UAVClassModel(nn.Module):
    """
    Backbone → multi-scale fusion neck → conv+attn → aggregator → head
    """
    def __init__(self, nn_conf):
        super().__init__()
        self.nn_conf = nn_conf
        #self.bb_model = StripNetHybrid()    # get_stripnet_dcn_small()
        self.bb_model = get_stripnet_dcn_small()
        '''
        self.bb_model = get_stripnet_small()    #StripNetHybrid()
        self.load_stripnet_weights(nn_conf)
        self.freeze_backbone(False)
        '''
        # --- infer backbone output channels automatically ---
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 384, 384)
            feats = self.bb_model(dummy)
            in_channels = [f.shape[1] for f in feats]
        print("Backbone feature channels:", in_channels)

        # --- fuse all features before neck ---
        self.fuse = FeatureFusionNeck(in_channels, out_ch=256)

        # --- neck ---
        self.conv1 = Conv(len(in_channels) * 256, 256, 3, 2)
        self.att = A2C2f(256, 256, n=4, a2=True, area=1)
        self.conv2 = Conv(256, 256, 1, 1)
        self.c3k2 = C3k2(512, 512, n=2, c3k=True, e=1)

        # --- aggregator & classifier ---
        self.aggregator = MultiScaleAggregator(in_ch=512, out_dim=256)
        self.head = ClassHead(in_dim=256, num_classes=nn_conf.num_classes)

    def load_stripnet_weights(self, nn_conf):
        from src.models.bb.load_models import load_weights_from_ckpt
        load_weights_from_ckpt(nn_conf, self.bb_model)


    def forward(self, x):
        feats = self.bb_model(x)                   # list of [B,C,H,W]
        fused_feats = self.fuse(feats)             # [B, 1024, H’,W’]
        x = self.conv1(fused_feats)                # [B, 256, ...]
        x_att = self.att(x)                        # [B, 256, ...]
        x = self.conv2(x_att)                      # [B, 256, ...]
        x = self.c3k2(torch.cat([x_att, x], dim=1))# [B, 512, ...]
        fused_vec = self.aggregator(x)             # [B, 256]
        logits = self.head(fused_vec)              # [B, num_classes]
        return logits

    @torch.no_grad()
    def freeze_backbone(self, freeze: bool = True):
        for p in self.bb_model.parameters():
            p.requires_grad = not freeze

    def backbone_parameters(self):
        return self.bb_model.parameters()

def test():

    from src.utils.utils_file_dir import get_proj_dir
    from src.conf.nn_conf import get_nn_cfg

    from src.conf.train_conf import get_train_cfg
    proj_dir = get_proj_dir()
    path2cfg = f"{proj_dir}in/config_files/"
    nn_conf = get_nn_cfg(path2cfg)
    train_conf = get_train_cfg(path2cfg)

    from src.utils.utils_nn import count_params_flops_thop, count_params_flops_fvcore
    model = UAVClassModel(nn_conf)
    count_params_flops_thop(model, input_size=(1, 3, 384, 384))
    count_params_flops_fvcore(model, input_size=(1, 3, 384, 384))


if __name__ == '__main__':
    test()
