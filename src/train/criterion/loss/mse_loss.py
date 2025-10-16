from torch.nn import functional as F
import torch


def focal_weighted_huber_loss(inputs, targets, weights=None, beta=1., activate='sigmoid', gamma=1, focal=False):
    l1_loss = torch.abs(inputs - targets)
    cond = l1_loss < beta
    loss = torch.where(cond, 0.5 * l1_loss ** 2 / beta, l1_loss - 0.5 * beta)
    if focal:
        loss *= (torch.tanh(beta * torch.abs(inputs - targets))) ** gamma if activate == 'tanh' else \
        (2 * torch.sigmoid(beta * torch.abs(inputs - targets)) - 1) ** gamma
    if weights is not None:
        loss *= weights.expand_as(loss)
    loss = torch.mean(loss)
    return loss


def weighted_mse_loss(inputs, targets, weights=None):
    loss = (inputs - targets) ** 2
    if weights is not None:
        loss *= weights.expand_as(loss)
    loss = torch.mean(loss)
    return loss

def weighted_focal_mse_loss(inputs, targets, weights=None, activate='sigmoid', beta=.2, gamma=1, focal=False):
    loss = (inputs - targets) ** 2
    if focal:
        loss *= (torch.tanh(beta * torch.abs(inputs - targets))) ** gamma if activate == 'tanh' else \
            (2 * torch.sigmoid(beta * torch.abs(inputs - targets)) - 1) ** gamma
    if weights is not None:
        loss *= weights.expand_as(loss)
    loss = torch.mean(loss)
    return loss


def weighted_l1_loss(inputs, targets, weights=None):
    loss = F.l1_loss(inputs, targets, reduction='none')
    if weights is not None:
        loss *= weights.expand_as(loss)
    loss = torch.mean(loss)
    return loss





def weighted_focal_l1_loss(inputs, targets, weights=None, activate='sigmoid', beta=.2, gamma=1):
    loss = F.l1_loss(inputs, targets, reduction='none')
    loss *= (torch.tanh(beta * torch.abs(inputs - targets))) ** gamma if activate == 'tanh' else \
        (2 * torch.sigmoid(beta * torch.abs(inputs - targets)) - 1) ** gamma
    if weights is not None:
        loss *= weights.expand_as(loss)
    loss = torch.mean(loss)
    return loss





def mse_loss_fn(pred, target, height_weight=0.25, pitch_weight=0.4, yaw_weight=0.3, roll_weight=0.3, eps=1.0e-8):
    """
    """
    height_loss = F.mse_loss(pred[:, 0], target[:, 0], reduction='mean') + eps
    weighted_height_loss = height_loss * height_weight
    #
    angle_yaw_loss = F.mse_loss(pred[:, 1], target[:, 1], reduction='mean') + eps
    weighted_angle_yaw_loss = angle_yaw_loss * yaw_weight
    #
    angle_roll_loss = F.mse_loss(pred[:, 2], target[:, 2], reduction='mean') + eps
    weighted_angle_roll_loss = angle_roll_loss * roll_weight
    #
    angle_pitch_loss = F.mse_loss(pred[:, 3], target[:, 3], reduction='mean') + eps
    weighted_angle_pitch_loss = angle_pitch_loss * pitch_weight
    #
    weighted_angle_loss = torch.stack([weighted_angle_yaw_loss, weighted_angle_roll_loss, weighted_angle_pitch_loss])
    #
    total_loss = weighted_height_loss + torch.sum(weighted_angle_loss) * (1.0 - height_weight)
    #total_loss /= tot_weights
    return {
            'total_loss': total_loss,
            'height_loss': height_loss.item(),
            'pitch_loss': angle_pitch_loss.item(), 'yaw_loss': angle_yaw_loss.item(), 'roll_loss': angle_roll_loss.item(),
            }