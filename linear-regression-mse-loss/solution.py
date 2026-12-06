import numpy as np


def mse_loss(input, target, reduction="mean"):
    sq_err = (input - target) ** 2
    if reduction == "mean":
        return float(np.mean(sq_err))
    elif reduction == "sum":
        return float(np.sum(sq_err))
    elif reduction == "none":
        return sq_err
    else:
        raise ValueError(f"Invalid reduction: {reduction}")
