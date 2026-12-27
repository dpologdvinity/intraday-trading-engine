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
    value of that feature. Invalid names, NaN values and any (day, feature) with fewer than
    `min_names` finite valid values are NaN, so a mostly missing feature gets no ranks.
    """
    x = np.asarray(x, float)
    valid = np.asarray(valid, bool)
    out = np.full(x.shape, np.nan)
    for d in range(x.shape[0]):
        for f in range(x.shape[2]):
            cols = np.flatnonzero(valid[d] & np.isfinite(x[d, :, f]))
            if cols.size >= min_names:
                out[d, cols, f] = (rankdata(x[d, cols, f]) - 1) / (cols.size - 1)
    return out
