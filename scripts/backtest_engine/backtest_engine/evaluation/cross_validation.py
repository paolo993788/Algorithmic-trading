"""Cross-validation splits without leakage, for labels that overlap in time.

Why ordinary k-fold fails. A label (target) of observation i often depends on information over an
interval [t0_i, t1_i], for example the return over the next 20 days. If a training observation's
interval overlaps the test period, the model is trained on information that lies inside the test
period (leakage): test scores are optimistic. Serial correlation adds a second channel: training
observations immediately after the test period carry information about its last labels.

Purging removes from the training set every observation whose label interval [t0, t1] overlaps the
span of the test labels [min t0_test, max t1_test]. The embargo also removes the h training
observations that immediately follow the test block (h = ceil(embargo x T)). Both follow Lopez de
Prado (2018), chapter 7.

Combinatorial purged cross-validation (Lopez de Prado, 2018, chapter 12): the T observations are
split into N contiguous groups and every choice of k groups is used once as the test set (C(N, k)
splits), each purged and embargoed around every test group. Each group is tested in C(N-1, k-1)
splits, and the splits can be assembled into phi = k C(N, k) / N complete backtest paths, which
gives a distribution of out-of-sample performance rather than a single path.

Inputs: t0 and t1 are integer positions or timestamps (one per observation, sorted by t0, with t0 <=
t1). Outputs: lists of (train, test) arrays of integer positions.
"""

from __future__ import annotations

import itertools
import math

import numpy as np


def _positions(t0, t1) -> tuple[np.ndarray, np.ndarray]:
    """Start and end of the labels as integers, after checking them."""
    t0, t1 = (
        v.astype("datetime64[ns]") if np.issubdtype(v.dtype, np.datetime64) else v
        for v in map(np.asarray, (t0, t1))
    )
    t0, t1 = t0.astype(np.int64), t1.astype(np.int64)
    if t0.shape != t1.shape or t0.ndim != 1:
        raise ValueError("t0 and t1 must be 1-D arrays of equal length")
    if np.any(t1 < t0):
        raise ValueError("each label must end on or after its start (t1 >= t0)")
    if np.any(np.diff(t0) < 0):
        raise ValueError("observations must be sorted by t0")
    return t0, t1


def _purged_train(t0, t1, test_blocks, embargo_obs: int) -> np.ndarray:
    """Positions left for training after the purge and the embargo around each test block."""
    keep = np.ones(t0.size, dtype=bool)
    for block in test_blocks:
        lo, hi = t0[block].min(), t1[block].max()
        keep &= (t1 < lo) | (t0 > hi)  # purge: no overlap with the span of the test labels
        after = block.max() + 1
        keep[after : after + embargo_obs] = False
    for block in test_blocks:
        keep[block] = False
    return np.flatnonzero(keep)


def purged_kfold(t0, t1, n_splits: int = 5, embargo: float = 0.0):
    """Contiguous test folds with purging and embargo, as a list of (train, test)."""
    t0, t1 = _positions(t0, t1)
    n = t0.size
    if not 2 <= n_splits <= n:
        raise ValueError("need 2 <= n_splits <= number of observations")
    h = int(math.ceil(embargo * n))
    folds = np.array_split(np.arange(n), n_splits)
    return [(_purged_train(t0, t1, [test], h), test) for test in folds]


def combinatorial_purged_splits(
    t0, t1, n_groups: int = 6, n_test_groups: int = 2, embargo: float = 0.0
) -> tuple:
    """Every choice of `n_test_groups` out of `n_groups` contiguous groups as the test set.

    Returns the splits, as a list of (train, test, numbers of the test groups), and the groups.
    """
    t0, t1 = _positions(t0, t1)
    n = t0.size
    if not 1 <= n_test_groups < n_groups <= n:
        raise ValueError("need 1 <= n_test_groups < n_groups <= number of observations")
    h = int(math.ceil(embargo * n))
    groups = np.array_split(np.arange(n), n_groups)
    splits = []
    for combo in itertools.combinations(range(n_groups), n_test_groups):
        blocks = [groups[g] for g in combo]
        splits.append((_purged_train(t0, t1, blocks, h), np.concatenate(blocks), combo))
    return splits, groups


def number_of_paths(n_groups: int, n_test_groups: int) -> int:
    """Complete backtest paths from the combinatorial splits: phi(N, k) = k C(N, k) / N."""
    return n_test_groups * math.comb(n_groups, n_test_groups) // n_groups
