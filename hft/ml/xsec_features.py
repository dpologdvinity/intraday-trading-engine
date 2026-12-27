"""Per-day cross-sectional rank normalisation of daily features (research wave 2).

Each feature is replaced by its percentile among the day's own valid names, so a model
sees only relative standing on that day and never another day's cross-section.
"""

import numpy as np
from scipy.stats import rankdata

MIN_NAMES = 5


def rank_normalise(x: np.ndarray, valid: np.ndarray, *, min_names: int = MIN_NAMES) -> np.ndarray:
    """(D, S, F) percentiles in [0, 1] per day and feature over that day's valid names.

    Ties get average ranks; ranks are scaled by n - 1 over the n valid names with a finite
    value. Invalid names, NaN values and days with fewer than `min_names` valid names are
    NaN.
    """
    x = np.asarray(x, float)
    valid = np.asarray(valid, bool)
    out = np.full(x.shape, np.nan)
    for d in range(x.shape[0]):
        if valid[d].sum() < min_names:
            continue
        for f in range(x.shape[2]):
            cols = np.flatnonzero(valid[d] & np.isfinite(x[d, :, f]))
            if cols.size == 1:
                out[d, cols, f] = 0.5
            elif cols.size > 1:
                out[d, cols, f] = (rankdata(x[d, cols, f]) - 1) / (cols.size - 1)
    return out
