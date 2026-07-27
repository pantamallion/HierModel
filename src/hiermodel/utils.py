"""Utility math functions shared across the hiermodel package."""

import numpy as np


def softmax(x, axis=-1):
    """Convert values into probabilities along one axis."""
    x = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def rmse(output, target):
    """Return RMSE between one output and one target."""
    return np.sqrt(np.mean((target - output) ** 2))
