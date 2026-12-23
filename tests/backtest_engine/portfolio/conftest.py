"""Random covariance matrices."""

import numpy as np
import pytest


@pytest.fixture
def random_cov():
    """A function of the number of assets and of a seed."""

    def draw(n, seed=0):
        rng = np.random.default_rng(seed)
        a = rng.standard_normal((n, n))
        corr = a @ a.T + n * np.eye(n)
        d = np.sqrt(np.diag(corr))
        vol = rng.uniform(0.05, 0.3, n)
        return corr / np.outer(d, d) * np.outer(vol, vol)

    return draw
