from torch.nn import functional as F
import torch

def robust_r2_score(pred: torch.Tensor,
                    target: torch.Tensor,
                    eps: float = 1.0e-8) -> torch.Tensor:
    """
    Compute the coefficient of determination (R²) in a numerically
    stable way.

    Args
    ----
    pred   : (N,) or (N, *) tensor of predictions
    target : tensor of same shape as `pred`
    eps    : small constant to keep the denominator > 0

    Returns
    -------
    torch.Tensor  Scalar tensor containing R² in the range [-1, 1].
                  Returns -1.0 if the target variance is ~0.
    """
    # Ensure contiguous flat view for simplicity
    pred_flat   = pred.view(-1)
    target_flat = target.view(-1)

    # Sum of squared residuals
    ss_res = torch.sum((target_flat - pred_flat) ** 2)

    # Total sum of squares
    t_mean = torch.mean(target_flat)
    ss_tot = torch.sum((target_flat - t_mean) ** 2)

    # If variance is ~0 the metric is ill-defined -> report -1
    #if ss_tot < eps:
    #    return torch.tensor(-1.0, device=pred.device)

    r2 = 1.0 - ss_res / (ss_tot + eps)

    # Clamp only to legal mathematical range, keep informative sign
    return torch.clamp(r2, min=-1.0, max=1.0)


# ------------------------------------------------------------------
# 2.  Wrapper producing a dict for multi-output regression
# ------------------------------------------------------------------
def multi_output_r2(pred, target, weights=[0.4, 0.3, 0.3]):
    """
    pred/target shape: (N, 4) → [height, yaw, roll, pitch]
    weights: optional list/tuple tensor of length 4
    """
    ''''
    if weights is None:
        weights = torch.tensor([1.0, 1.0, 1.0, 1.0],
                               device=pred.device)
    else:
        weights = torch.tensor(weights, device=pred.device)

    comp_r2_angles = torch.stack([
        robust_r2_score(pred[:,  i ], target[:, i])
        for i in range(3)
    ])
    '''

    #comp_r2_height = robust_r2_score(pred[:, 0], target[:, 0])

    #comp_r2_yaw = comp_r2_angles[0] * weights[1]
    #comp_r2_roll = comp_r2_angles[1] * weights[2]
    #comp_r2_pitch = comp_r2_angles[2] * weights[3]

    #weighted_total = torch.sum(comp_r2_angles * weights)# / torch.sum(weights)
    #weighted_height  = comp_r2_height * weights[0]
    #weighted_total = weighted_angles + weighted_height * (1.0 - weights[0])

    return {
        #"height_r2": comp_r2_height.item(),
        #"yaw_r2"   : comp_r2_angles[0].item(),
        #"roll_r2"  : comp_r2_angles[1].item(),
        #"pitch_r2" : comp_r2_angles[2].item(),
       # "total_r2" : weighted_total
    }


if __name__ == '__main__':
    pass