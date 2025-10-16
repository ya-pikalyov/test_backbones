
import torch
import torch.nn as nn
from src.stripnet.stripnet_model import get_stripnet_small
from src.inception_next_model import get_inception_next_model
from src.utils import load_weights_from_ckpt
from src.med_vit.med_vit_feats import MedViTImageWrapper
from src.mobile_clip.get_image_feats import MobileCLIPImageWrapper

class NewFeatureExtractor(nn.Module):
    def __init__(self, device, path2ckpt, model_name):
        super().__init__()
        self.model_name= model_name
        self.device = device
        self.path2ckpt = path2ckpt
        self.backbone = self.get_bb(self.model_name)

        if "stripnet" in model_name:
            self.num_features = self.backbone.embed_dims[-1]
        elif "medvit" in model_name:
            dummy = torch.randn(1, 3, 224, 224).to(self.device)
            with torch.no_grad():
                out = self.backbone(dummy, return_spatial=False)
            self.num_features = out.shape[1]
        elif "mobileclip" in model_name:
            visual = self.backbone.model.visual
            if hasattr(visual, 'output_dim'):
                self.num_features = visual.output_dim
            elif hasattr(visual, 'proj'):
                self.num_features = visual.proj.out_features
            else:
                last_layer = None
                for m in reversed(list(visual.modules())):
                    if isinstance(m, torch.nn.Linear):
                        last_layer = m
                        break
                if last_layer is not None:
                    self.num_features = last_layer.out_features
                else:
                    dummy = torch.randn(1, 3, 224, 224).to(self.device)
                    with torch.no_grad():
                        out = visual(dummy)
                    self.num_features = out.shape[1]
        elif "resnet50" in model_name:
            self.num_features = self.backbone.feature_info[-1]['num_chs']
        else:
            self.num_features = self.backbone.num_features
        # final pooling to remove spatial dims
        self.global_pool = nn.AdaptiveAvgPool2d(1)  # output (B, C, 1, 1)

    def get_bb(self, model_name):
        if model_name == "stripnet_small":
            bb = get_stripnet_small()
            bb = load_weights_from_ckpt(bb, device=self.device, path2ckpt_model=self.path2ckpt)
            return bb
        elif model_name in ["medvit_small", "medvit_base", "medvit_large"]:
            variant = model_name.split("_")[1]
            bb = MedViTImageWrapper(variant=variant,
                                    pretrained_path=self.path2ckpt,
                                    device=self.device,
                                    partial_unfreeze=False)
            return bb
        elif model_name.startswith("mobileclip"):
            mapping = {
                "mobileclip2_s0": "MobileCLIP2-S0",
                "mobileclip2_s2": "MobileCLIP2-S2",
                "mobileclip2_s3": "MobileCLIP2-S3",
                "mobileclip2_s4": "MobileCLIP2-S4",
                "mobileclip_s1": "MobileCLIP-S1",
                "mobileclip_s2": "MobileCLIP-S2",
                "mobileclip_b": "MobileCLIP-B",
            }
            variant = mapping.get(model_name)
            return MobileCLIPImageWrapper(variant=variant,
                                        path2model=self.path2ckpt,
                                        device=self.device)
        elif model_name == "resnet50":
            import timm
            bb = timm.create_model("resnet50", pretrained=True, features_only=True)
            return bb
        else:
            bb = get_inception_next_model(type_model=self.model_name)
            bb = load_weights_from_ckpt(bb, device=self.device, path2ckpt_model=self.path2ckpt)
            return bb

    def forward(self, x):
        """
        x: (B, C, H, W) -> features: (B, self.num_features)
        """
        if "medvit" in self.model_name:
            x = self.backbone(x, return_spatial=False)
        elif self.model_name.startswith("mobileclip"):
            feats = self.backbone(x, return_spatial=False)  # [B, D]
            return feats
        elif "resnet50" in self.model_name:
            x = self.backbone(x)[-1]
            x = self.global_pool(x)
            x = torch.flatten(x, 1)
        else:
            x = self.backbone.forward_features(x)[-1]  # (B, C, H, W)
            x = self.global_pool(x)                   # (B, C, 1, 1)
            x = torch.flatten(x, 1)                   # (B, C)
        return x