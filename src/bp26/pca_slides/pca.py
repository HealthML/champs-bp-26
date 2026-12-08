"""PCA as in "Mathematics for Machine Learning", chapter 10."""

import numpy as np


def fit(data):
    """Return the mean, the eigenvalues of S = (1/N) Xc^T Xc (descending) and its eigenvectors.

    The eigenvectors are the rows of the last result. They come from an SVD of the centred
    data, which also covers N < D without building the D x D covariance matrix.
    """
    mean = data.mean(axis=0)
    _, singular, rows = np.linalg.svd(data - mean, full_matrices=False)
    return mean, singular**2 / len(data), rows


def codes(data, mean, basis):
    """Coordinates z = B^T (x - mean) of every row of `data` in the principal subspace."""
    return (data - mean) @ basis.T


def reconstruct(data, mean, basis):
    """Projection of every row of `data` onto the principal subspace, back in data space."""
    return mean + codes(data, mean, basis) @ basis
