import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip


class MobileCLIPImageWrapper(nn.Module):
    """
    Обёртка над MobileCLIP image encoder.
    Может возвращать spatial features [B, C, H, W] через Timm API.
    """

    def __init__(self, variant='', pretrained=True, partial_unfreeze=True, device="cuda", path2model=''):
        super().__init__()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name=variant,
            pretrained=path2model,
            device=device
        )
        self.device = device
        self.model.to(device)
        
        # Заморозка
        for p in self.model.parameters():
            p.requires_grad = False

        if partial_unfreeze:
            # разморозим projection
            if hasattr(self.model.visual, "proj") and self.model.visual.proj is not None:
                for p in self.model.visual.proj.parameters():
                    p.requires_grad = True
            # разморозим последний блок
            if hasattr(self.model.visual, "trunk") and hasattr(self.model.visual.trunk, "blocks"):
                last_block = self.model.visual.trunk.blocks[-1]
                for p in last_block.parameters():
                    p.requires_grad = True

    def forward(self, images: torch.Tensor, return_spatial=True):
        if images.device != self.device:
            images = images.to(self.device)

        if return_spatial:
            # timm trunk feature maps
            feats = self.model.visual.trunk.forward_features(images)  # [B, C, H, W]
            return feats
        else:
            # глобальный embedding
            image_features = self.model.encode_image(images)  # [B, D]
            return F.normalize(image_features, dim=-1)
