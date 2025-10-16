import cv2
import math
import numpy as np
import albumentations as A
from src.ds.aug.aug_hv_flip import RotateWithYaw

# ====== Пример данных ======
yaw_deg_original = 45.0  # из CSV
yaw_rad_original = math.radians(yaw_deg_original)

# Берём любую картинку (например, PNG из твоего датасета)
img = cv2.imread("/home/servml/Документы/datasets/GTA-UAV-LR/drone/images/400_0001_0000021025.png")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# ====== Создаём пайплайн с одним RotateWithYaw ======
rot_aug = A.Compose([
    RotateWithYaw(limit=5, border_mode=cv2.BORDER_REFLECT_101, p=1.0)
], additional_targets={})  # important: yaw идёт внутри самого класса

# ====== Применяем трансформацию ======
# Обычно yaw передаётся в albumentations через data['yaw'] и меняется внутри кастомного трансформера.
# Для теста можно просто напечатать до/после внутри самого RotateWithYaw, или создать mock, который выводит.

# Мок: применим несколько раз, чтобы увидеть разные углы
for i in range(3):
    data = {"image": img, "yaw": yaw_deg_original}
    aug_data = rot_aug(**data)
    img_aug = aug_data["image"]
    yaw_new = aug_data["yaw"]

    print(f"Test {i+1}:")
    print(f"  Before: yaw={yaw_deg_original:.2f}°")
    print(f"  After:  yaw={yaw_new:.2f}°")
    print("---")

    # Сохраним картинку, чтобы убедиться визуально
    img_bgr = cv2.cvtColor(img_aug, cv2.COLOR_RGB2BGR)
    cv2.imwrite(f"rotated_test_{i+1}.jpg", img_bgr)