from PIL import Image, ImageFile
import random
import albumentations as A
from albumentations.core.transforms_interface import DualTransform
import cv2
import numpy as np


def wrap_deg(a):
    # в диапазон [-180, 180)
    return ((a + 180) % 360) - 180


class RotateWithYaw(DualTransform):
    def __init__(self, limit=15, border_mode=cv2.BORDER_CONSTANT, value=0,
                 interpolation=cv2.INTER_LINEAR, p=0.5, always_apply=False):
        # ВАЖНО: не передаём always_apply в super
        super().__init__(p=1.0 if always_apply else p)
        self.limit = (-abs(limit), abs(limit))
        self.border_mode = border_mode
        self.value = value
        self.interpolation = interpolation

    def apply(self, img, angle=0, **params):
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), flags=self.interpolation,
                              borderMode=self.border_mode, borderValue=self.value)

    def apply_to_yaw(self, yaw, angle=0, **params):
        return wrap_deg(yaw + angle)

    def get_params(self):
        return {"angle": random.uniform(*self.limit)}

    @property
    def targets(self):
        return {"image": self.apply, "yaw": self.apply_to_yaw}

class HFlipWithYaw(DualTransform):
    def __init__(self, p=0.5, always_apply=False):
        super().__init__(p=1.0 if always_apply else p)
    def apply(self, img, **_): return img[:, ::-1, ...]
    def apply_to_yaw(self, yaw, **_): return wrap_deg(180 - yaw)
    @property
    def targets(self): return {"image": self.apply, "yaw": self.apply_to_yaw}

class VFlipWithYaw(DualTransform):
    def __init__(self, p=0.5, always_apply=False):
        super().__init__(p=1.0 if always_apply else p)
    def apply(self, img, **_): return img[::-1, :, ...]
    def apply_to_yaw(self, yaw, **_): return wrap_deg(-yaw)
    @property
    def targets(self): return {"image": self.apply, "yaw": self.apply_to_yaw}

class TransposeWithYaw(DualTransform):
    def __init__(self, p=0.5, always_apply=False):
        super().__init__(p=1.0 if always_apply else p)
    def apply(self, img, **_): return np.transpose(img, (1, 0, 2))
    def apply_to_yaw(self, yaw, **_): return wrap_deg(90 - yaw)
    @property
    def targets(self): return {"image": self.apply, "yaw": self.apply_to_yaw}



def test():
    mean_val = [0.5482, 0.5699, 0.3986]
    std_val = [0.8841, 0.7608, 0.6043]

    train_tfms = A.Compose([
        # ... ваши фотометрические аугментации ...
        RotateWithYaw(limit=12, p=0.4),
        HFlipWithYaw(p=1),  # используйте осторожно: это «зеркало», физически не равно чистому yaw
        # VFlipWithYaw/TransposeWithYaw — опционально
        A.Resize(224, 224),
        A.Normalize(mean=mean_val, std=std_val),
    ], )

    img = Image.open(r'/home/servml/Документы/datasets/UAV_VisLoc_dataset/01/drone/01_0003.JPG')
    img = img.convert('RGB')
    print(type(img))
    # В __getitem__

     #self.transforms_aug(image=np.array(img))["image"]
    out = train_tfms(image=np.array(img), yaw=float(182))
    img_aug, yaw_aug = out["image"], out["yaw"]
    print(img_aug, yaw_aug)


if __name__ == '__main__':
    pass