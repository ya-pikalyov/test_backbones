import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.bb.yolov13.YOLOv13.ultralytics.models.yolo import YOLO

class YOLOv13FPNClassifier(nn.Module):
    """
    FPN-style classifier based on YOLOv13 backbone.
    Produces P3, P4, P5 feature maps and merges them for classification.
    """

    def __init__(
        self,
        cfg_path: str,
        weights_path: str,
        freeze_backbone=False,
        save_idx=None,
    ):
        super().__init__()
        self.save_idx = save_idx

        # --- 1. Load YOLOv13 backbone ---
        self.yolo = YOLO(cfg_path)
        ckpt = torch.load(weights_path, map_location="cpu")

        if hasattr(ckpt, "state_dict"):
            state_dict = ckpt.state_dict()
        elif "model" in ckpt and hasattr(ckpt["model"], "state_dict"):
            state_dict = ckpt["model"].state_dict()
        else:
            state_dict = ckpt

        self.yolo.model.load_state_dict(state_dict, strict=False)
        self.backbone = self.yolo.model.model  # nn.Sequential of modules

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False


    # ---------------------------------------------------
    def extract_backbone_feats(self, x):
        """Return backbone feature maps [P3, P4, P5]"""
        feats = []
        for i, m in enumerate(self.backbone):
            if i >= 9:
                break
            x = m(x)
            if i in self.save_idx:
                feats.append(x)
        return feats  # [P3, P4, P5]

if __name__ == "__main__":
    cfg_path = "/home/servml/Документы/code/Yaroslav/test_bb_uav/in/models/cfg/yolov13.yaml"
    weights_path = "/home/servml/Документы/code/Yaroslav/test_bb_uav/in/models/weights/yolov13n.pt"

    model = YOLOv13FPNClassifier(cfg_path, weights_path, freeze_backbone=True, save_idx=[8,])
    x = torch.randn(1, 3, 512, 512)
    res = model.extract_backbone_feats(x)
    print(res)
    print(len(res))
    print(res[0].shape)
    #print(f"P3: {p3.shape}, P4: {p4.shape}, P5: {p5.shape}")