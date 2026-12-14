import numpy as np


def power(matrix, exponent):
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    if values.min() <= 0:
        raise ValueError("Increase covariance regularization")
    return (vectors * values**exponent) @ vectors.T


def gaussian_map(source, target, ridge):
    """Quadratic-cost Monge map for regularized Gaussians, row convention."""

    def covariance(x):
        return np.atleast_2d(np.cov(x.T)) + ridge * np.eye(x.shape[1])

    a, b = covariance(source), covariance(target)
    root, inv = power(a, 0.5), power(a, -0.5)
    return inv @ power(root @ b @ root, 0.5) @ inv
