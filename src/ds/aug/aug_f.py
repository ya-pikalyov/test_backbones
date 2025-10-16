import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.ds.aug.aug_hv_flip import HFlipWithYaw, VFlipWithYaw, TransposeWithYaw, RotateWithYaw
import random
import cv2
import numpy as np
from albumentations.core.transforms_interface import ImageOnlyTransform
import math


def var_to_std_range(vmin, vmax):
    return (math.sqrt(vmin/255.0), math.sqrt(vmax/255.0))

class JPEGCompress(ImageOnlyTransform):
    def __init__(self, quality_lower=55, quality_upper=95, always_apply=False, p=0.5):
        super().__init__(p=p)
        self.ql = int(quality_lower)
        self.qu = int(quality_upper)

    def apply(self, img, quality=90, **params):
        # ожидаем uint8 BGR/RGB с C=1/3/4 каналами до Normalize
        has_alpha = (img.ndim == 3 and img.shape[2] == 4)
        if has_alpha:
            rgb = img[..., :3]
            alpha = img[..., 3]
        else:
            rgb = img

        # cv2.imencode требует uint8
        if rgb.dtype != np.uint8:
            rgb8 = np.clip(rgb, 0, 255).astype(np.uint8)
        else:
            rgb8 = rgb

        ok, buf = cv2.imencode('.jpg', rgb8, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            return img  # fallback без изменений

        dec = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if has_alpha:
            if dec.ndim == 2:  # grayscale после декодирования
                dec = cv2.cvtColor(dec, cv2.COLOR_GRAY2BGR)
            dec = np.dstack([dec, alpha])

        return dec

    def get_params(self):
        return {"quality": random.randint(self.ql, self.qu)}


class RandomSunFlareVarRadius(ImageOnlyTransform):
    def __init__(self, radius_range=(80, 120), flare_roi=(0,0,1,0.7),
                 angle_lower=0.0, angle_upper=1.0,
                 num_flare_circles_lower=6, num_flare_circles_upper=10,
                 src_color=(255, 255, 255),
                 always_apply=False, p=0.15):
        super().__init__(p=p)
        self.rmin, self.rmax = map(int, radius_range)
        self.flare_roi = flare_roi
        self.angle_lower = angle_lower
        self.angle_upper = angle_upper
        self.num_flare_circles_lower = num_flare_circles_lower
        self.num_flare_circles_upper = num_flare_circles_upper
        self.src_color = src_color

    def apply(self, img, radius=100, **params):
        t = A.RandomSunFlare(flare_roi=self.flare_roi, angle_range=(self.angle_lower, self.angle_upper),
                             num_flare_circles_range=(self.num_flare_circles_lower, self.num_flare_circles_upper),
                             src_radius=int(radius),          # у тебя уже int — ок
                             src_color=self.src_color,
                             p=1.0
        )
        return t(image=img)["image"]

    def get_params(self):
        return {"radius": random.randint(self.rmin, self.rmax)}



def get_train_aug(mean, std, H, W):
    train_tfms = A.Compose([
        # ===== Геометрия с коррекцией yaw =====
        A.OneOf([A.HorizontalFlip(p=0.25),
                           A.VerticalFlip(p=0.1),
                           A.Transpose(p=0.1),
                            A.Rotate(limit=5,        # ±5° для устойчивости
                                     border_mode=cv2.BORDER_REFLECT_101,
                                     p=0.25),
        ], p=0.45),

        # ===== Фотометрика =====
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=25, val_shift_limit=20),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        ], p=0.35),

        # ===== Шумы/искажения =====
        A.OneOf([
            A.GaussNoise(std_range=var_to_std_range(5.0, 20.0),
                         mean_range=(0.0, 0.0),
                         per_channel=True, noise_scale_factor=1),
            A.ISONoise(color_shift=(0.01, 0.04), intensity=(0.08, 0.25)),
            JPEGCompress(quality_lower=65, quality_upper=95),
            A.Downscale(scale_range=(0.85, 0.95)),
        ], p=0.25),

        # ===== Блюр/шарпен =====
        A.OneOf([
            A.MotionBlur(blur_limit=5),
            A.GaussianBlur(blur_limit=3),
            A.Sharpen(alpha=(0.05, 0.12), lightness=(0.95, 1.05)),
        ], p=0.15),

        # ===== Случайные пропуски =====
        A.CoarseDropout(num_holes_range=(1, 1),
                        hole_height_range=(0.04, 0.08),
                        hole_width_range=(0.04, 0.08),
                        fill=0, p=0.08),

        # ===== Ресайз и нормализация =====
        A.Resize(H, W),
        ToTensorV2(),
    ])
    return train_tfms

if __name__ == '__main__':
    pass