import numpy as np


def train_linear_regression(
    input: np.ndarray,
    target: np.ndarray,
    lr: float,
    epochs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    input:  shape (batch_size, in_features)
    target: shape (batch_size,), one target value per sample
    lr: learning rate
    epochs: number of full-batch gradient-descent steps

    Returns:
        weight: shape (1, in_features)
        bias: shape (1,)
    """
    weight = np.zeros((1, input.shape[1]))
    bias = np.zeros(1)
    target = target.reshape(-1, 1)

    for _ in range(epochs):
        grad_weight, grad_bias = mse_gradient(input, weight, bias, target)
        weight, bias = gd_step(weight, bias, grad_weight, grad_bias, lr)

    return weight, bias
