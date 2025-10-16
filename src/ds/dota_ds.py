import numpy as np
import cv2

def obb_to_hbb(obb):
    """
    Convert Oriented Bounding Box (OBB) to Horizontal Bounding Box (HBB).

    Args:
        obb (list): List of 8 coordinates representing the OBB [x1, y1, x2, y2, x3, y3, x4, y4].

    Returns:
        list: List of 4 coordinates representing the HBB [xmin, ymin, xmax, ymax].
    """
    points = np.array(obb).reshape(4, 2)
    rect = cv2.minAreaRect(points)
    box = cv2.boxPoints(rect)
    box = np.int0(box)
    xmin, ymin = np.min(box, axis=0)
    xmax, ymax = np.max(box, axis=0)
    return [xmin, ymin, xmax, ymax]



class ObjectDOTADataset(Dataset):

    def __init__(self,):
        pass

    def __getitem__(self, idx):
        pass

    def __len__(self):
        pass
