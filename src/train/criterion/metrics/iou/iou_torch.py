from torchmetrics.detection import CompleteIntersectionOverUnion
from torchmetrics.detection import DistanceIntersectionOverUnion
from torchmetrics.detection import GeneralizedIntersectionOverUnion
from torchmetrics.detection import IntersectionOverUnion
import torch

dict_iou = {
            'iou': IntersectionOverUnion(),
            'giou': GeneralizedIntersectionOverUnion(),
            'ciou':CompleteIntersectionOverUnion(),
            'diou': DistanceIntersectionOverUnion()
            }



def comp_iou_metric(name, pred_tensor, target_tensor):
    #assert pred_tensor.size() == target_tensor.size()

    assert name in ['iou', 'giou', 'ciou', 'diou'], 'error name_iou should be one of iou, giou, ciou, diou'

    iou_metric = dict_iou[name]

    res = iou_metric(pred_tensor, target_tensor)[name]
    return res


def test():
    preds = [
                {
                    "boxes": torch.tensor([[296.55, 93.96, 314.97, 152.79], [298.55, 98.96, 314.97, 151.79]]),
                    "scores": torch.tensor([0.236, 0.56]),
                    "labels": torch.tensor([4, 5]),
                }
            ]

    target = [
                {
                    "boxes": torch.tensor([[300.00, 100.00, 315.00, 150.00]]),
                    "labels": torch.tensor([5]),
                }
            ]


    res = comp_iou_metric('ciou', preds, target)
    print(res)



if __name__ == '__main__':
    test()







