import numpy as np


def mse_gradient(
    input: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None,
    target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    input:  shape (batch_size, in_features)
    weight: shape (out_features, in_features)
    bias:   shape (out_features,), or None
    target: shape (batch_size, out_features)

    Returns:
        grad_weight: same shape as weight
        grad_bias: same shape as bias, or None if bias is None
    """
    pred = input @ weight.T
    if bias is not None:
        pred = pred + bias

    n = target.size
    d_pred = 2 * (pred - target) / n

    grad_weight = d_pred.T @ input
    if bias is not None:
        grad_bias = d_pred.sum(axis=0)
    else:
        grad_bias = None

    return grad_weight, grad_bias
