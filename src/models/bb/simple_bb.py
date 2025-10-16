import torch.nn as nn

class SimpleConvBackbone(nn.Module):
    """
    A lightweight convolutional backbone for edge devices.
    Returns multi-scale feature maps [C2, C3, C4].
    """

    def __init__(self, in_chans=3, base_ch=32):
        super().__init__()
        # Stage 1 (C2): 1/4 resolution
        self.stage1 = nn.Sequential(
            nn.Conv2d(in_chans, base_ch, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True),

            nn.Conv2d(base_ch, base_ch, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_ch),
            nn.ReLU(inplace=True),
        )

        # Stage 2 (C3): 1/8 resolution
        self.stage2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_ch * 2),
            nn.ReLU(inplace=True),
        )

        # Stage 3 (C4): 1/16 resolution
        self.stage3 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_ch * 4),
            nn.ReLU(inplace=True),
        )

        # Stage 4 (C5): 1/32 resolution
        self.stage4 = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch * 8, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(base_ch * 8),
            nn.ReLU(inplace=True),
        )

        self.out_channels = [base_ch, base_ch * 2, base_ch * 4, base_ch * 8]

    def forward_features(self, x):
        c2 = self.stage1(x)   # 1/4 res
        c3 = self.stage2(c2)  # 1/8 res
        c4 = self.stage3(c3)  # 1/16 res
        c5 = self.stage4(c4)  # 1/32 res
        return [c2, c3, c4, c5]

    def forward(self, x):
        return self.forward_features(x)