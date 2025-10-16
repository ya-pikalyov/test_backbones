import torch
import torch.nn as nn
import timm
from typing import List, Tuple, Sequence


class EfficientFormerV2Backbone(nn.Module):
    """
    EfficientFormerV2 backbone for feature extraction.

    Outputs multi-scale feature maps (like C3, C4, C5) for use in
    segmentation, detection, or classification tasks.

    Args:
        model_name: str — model key (e.g., 'efficientformerv2_s0', 's1', 's2', 'l')
        pretrained: bool — load pretrained ImageNet weights
        out_indices: tuple — which backbone stages to output
        in_chans: int — number of input channels
    """

    def __init__(
        self,
        model_name: str = "efficientformerv2_s1",
        pretrained: bool = True,
        out_indices: Sequence[int] = (1, 2, 3),
        in_chans: int = 3,
    ):
        super().__init__()

        # Create timm model with access to intermediate stages
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,  # outputs intermediate feature maps
            out_indices=out_indices,
            in_chans=in_chans,
        )

        # Extract meta info
        self.feature_info = self.backbone.feature_info
        self.out_channels = [self.feature_info.channels(i) for i in range(len(out_indices))]
        self.strides = [self.feature_info.reduction(i) for i in range(len(out_indices))]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Forward pass.
        Returns a list of feature maps [C3, C4, C5]-like.
        """
        feats: List[torch.Tensor] = self.backbone(x)
        return feats


# -------------------------------
# Example: test the backbone
# -------------------------------
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Create EfficientFormerV2 backbone
    model = EfficientFormerV2Backbone(
        model_name="efficientformerv2_s1",
        pretrained=True,          # 🔹 load pretrained weights
        out_indices=(1, 2, 3),    # three scales (C3-C5)
        in_chans=3,
    ).to(device)

    # Dummy input
    x = torch.randn(1, 3, 512, 512).to(device)

    # Forward
    with torch.no_grad():
        feats = model(x)

    print("✅ Feature maps extracted:")
    for i, f in enumerate(feats):
        print(f"  Level {i}: shape={tuple(f.shape)} | stride={model.strides[i]} | channels={model.out_channels[i]}")
