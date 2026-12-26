"""The dawn check: a retrained model goes to work only if it beats the one it replaces."""

from typing import NamedTuple

import numpy as np


class Decision(NamedTuple):
    deploy: bool
    gain_mm: float  # how much smaller the new model's average error is
    low_mm: float  # the gain we can be 95% sure of


def compare(old_errors, new_errors, resamples=4000, seed=0):
    """Decide from both models' errors (mm) on the same held-out images.

    Images are redrawn with replacement many times to see how much of the gain could be luck in
    which images were held out. The new model must still win in 95% of the redraws.
    """
    gain = np.abs(np.asarray(old_errors, float)) - np.abs(np.asarray(new_errors, float))
    if not np.isfinite(gain).all():
        return Decision(False, float("nan"), float("nan"))  # a broken model never deploys
    picks = np.random.default_rng(seed).integers(0, len(gain), (resamples, len(gain)))
    low = float(np.quantile(gain[picks].mean(axis=1), 0.05))
    return Decision(low > 0, float(gain.mean()), low)
