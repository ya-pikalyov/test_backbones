from src.train.criterion.loss import *


'''
assym_ml    --> AsymmetricLossMultiLabel
assym_sl    --> AsymmetricLossSingleLabel
bce --> BinaryCrossEntropy
lab_smooth_cse  --->    LabelSmoothingCrossEntropy
cse --->    SoftTargetCrossEntropy
jsd_cse --->    JsdCrossEntropy
'''
arr_loss_type = ['assym_ml', 'assym_sl', 'bce', 'cse', 'soft_cse',  'jsd_cse']


def get_loss_func(loss_type, label_smooth_coef=0.2, eps=1e-8):
    """
    :param loss_type:
    :param label_smooth_coef:
    :param eps:
    :return:
    """
    assert loss_type in arr_loss_type, f'loss_type should be {arr_loss_type}'

    loss_func = None
    if loss_type == 'assym_ml':
        loss_func = AsymmetricLossMultiLabel(eps=eps)
    elif loss_type == 'assym_sl':
        loss_func = AsymmetricLossSingleLabel(eps=eps)
    elif loss_type == 'bce':
        loss_func = BinaryCrossEntropy(smoothing=label_smooth_coef)
    elif loss_type == 'cse':
        loss_func = LabelSmoothingCrossEntropy(smoothing=label_smooth_coef)
    elif loss_type == 'soft_cse':
        loss_func = SoftTargetCrossEntropy()
    elif loss_type == 'jsd_cse':
        loss_func = JsdCrossEntropy(smoothing=label_smooth_coef)
    return loss_func