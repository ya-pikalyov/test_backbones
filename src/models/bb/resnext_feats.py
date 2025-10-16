from torchvision.io import decode_image
from torchvision.models import resnext101_64x4d, ResNeXt101_64X4D_Weights
import torch
import torch.nn as nn


class ResNeXt101FeatureExtractor(nn.Module):
    def __init__(self, pretrained: bool = True):
        """
        Initializes a ResNeXt101_64x4d feature extractor.

        Args:
            pretrained (bool): Whether to initialize with ImageNet pretrained weights.
        """
        super().__init__()
        # Load ResNeXt101 with optional pretrained weights
        self.backbone = resnext101_64x4d(weights=ResNeXt101_64X4D_Weights.IMAGENET1K_V1 if pretrained else None)

        # Remove the classification head (fc layer)
        self.features = nn.Sequential(*list(self.backbone.children())[:-2])  # Up to last convolutional block

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward function to extract features.

        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W).

        Returns:
            torch.Tensor: Feature map of shape (B, 2048, H/32, W/32).
        """
        return self.features(x)

# Instantiate the extractor
extractor = ResNeXt101FeatureExtractor(pretrained=True).cuda()

# Example input (batch size 8, 3-channel image, 224x224)
input_tensor = torch.randn(1, 3, 224, 224).cuda()

# Extract features
with torch.no_grad():
    features = extractor(input_tensor)

print("Feature shape:", features.shape)  # Should be (8, 2048, 7, 7) for 224x224 input
