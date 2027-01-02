"""Per-day rank normalisation (wave 2, Review Focus 1)."""

import numpy as np

from hft.ml.xsec_features import rank_normalise


def test_rank_normalise_uses_only_the_days_valid_names():
    x = np.array(
        [
            [[1.0], [2.0], [3.0], [4.0], [5.0], [100.0]],
            [[5.0], [5.0], [1.0], [2.0], [np.nan], [3.0]],
            [[1.0], [2.0], [3.0], [4.0], [5.0], [6.0]],
        ]
    )
    valid = np.ones((3, 6), bool)
    valid[0, 5] = False  # an invalid outlier must not shift the others
    valid[2, 2:] = False  # fewer than 5 valid names
    out = rank_normalise(x, valid)
    assert np.allclose(out[0, :5, 0], [0, 0.25, 0.5, 0.75, 1.0]) and np.isnan(out[0, 5, 0])
    assert np.allclose(out[1, [0, 1, 2, 3, 5], 0], [0.875, 0.875, 0, 0.25, 0.5])  # ties
    assert np.isnan(out[1, 4, 0])  # NaN value stays missing
    assert np.isnan(out[2]).all()
    later = x.copy()
    later[2] *= -1  # another day's values never matter
    assert np.allclose(rank_normalise(later, valid)[:2], out[:2], equal_nan=True)


def test_rank_normalise_needs_min_names_finite_values_per_feature():
    x = np.array([[[1.0, 1.0], [2.0, np.nan], [3.0, np.nan], [4.0, np.nan], [5.0, 2.0]]])
    out = rank_normalise(x, np.ones((1, 5), bool))
    assert np.allclose(out[0, :, 0], [0, 0.25, 0.5, 0.75, 1.0])
    assert np.isnan(out[0, :, 1]).all()  # only 2 finite values: no pseudo-ranks
