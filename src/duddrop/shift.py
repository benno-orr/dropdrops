"""Is this sample close enough to the training sample for the model to mean anything?

The shipped model was fit on one dataset and has not been validated on another.
That makes a distribution check part of using it responsibly rather than an
optional extra: if a predictor's distribution here looks nothing like it did in
training, the model is extrapolating and its ranking should not be trusted.

The check is deliberately simple and non-parametric -- per feature, the fraction
of this sample's cells falling outside the training interquartile range, and the
shift in median expressed in training MAD units.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .features import FEATURE_NAMES
from .model import DEFAULT_REFERENCE


# A median shifted by more than this many training MADs is called out. Chosen to
# be loose: it should fire on genuinely different data, not on ordinary
# sample-to-sample variation.
DEFAULT_SHIFT_TOLERANCE = 2.0

# A training MAD this small relative to the feature's own central spread means
# the feature is saturated -- CellBender's cell probability is pinned against one
# for retained barcodes -- and a shift measured in MADs is meaningless. Such
# features are reported but never flagged on median shift; read their
# `fraction_outside_training_iqr` instead.
DEGENERATE_SCALE_RATIO = 0.01


def load_reference(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path is not None else DEFAULT_REFERENCE
    if not path.exists():
        raise FileNotFoundError(f"training reference not found at {path}")
    return pd.read_csv(path).set_index("feature")


def covariate_shift(
    features: pd.DataFrame,
    reference: pd.DataFrame | None = None,
    tolerance: float = DEFAULT_SHIFT_TOLERANCE,
) -> pd.DataFrame:
    """Per-feature comparison of this sample against the training distribution.

    Only cells complete across every predictor are compared, because those are
    the cells the model actually scores and the population the reference was
    built from. Comparing a wider set would shift the medians for reasons that
    have nothing to do with the sample being different.
    """
    reference = reference if reference is not None else load_reference()
    usable = [x for x in FEATURE_NAMES if x in features.columns]
    numeric = features[usable].apply(pd.to_numeric, errors="coerce")
    scorable = numeric[numeric.notna().all(axis=1)]
    rows = []
    for feature in usable:
        if feature not in reference.index:
            continue
        ref = reference.loc[feature]
        values = scorable[feature]
        if not len(values):
            rows.append({
                "feature": feature, "n": 0,
                "sample_median": np.nan, "training_median": float(ref["median"]),
                "median_shift_in_training_mads": np.nan,
                "fraction_outside_training_iqr": np.nan,
                "scale_assessable": False, "flagged": True,
                "reason": "no scorable cells",
            })
            continue
        mad = float(ref["mad"])
        spread = float(ref["q99"]) - float(ref["q01"])
        assessable = mad > 1e-8 and (spread <= 0 or mad >= DEGENERATE_SCALE_RATIO * spread)
        shift = (float(values.median()) - float(ref["median"])) / mad if assessable else np.nan
        outside = float(
            ((values < float(ref["q25"])) | (values > float(ref["q75"]))).mean()
        )
        flagged = bool(assessable and np.isfinite(shift) and abs(shift) > tolerance)
        rows.append({
            "feature": feature,
            "n": int(len(values)),
            "sample_median": float(values.median()),
            "training_median": float(ref["median"]),
            "median_shift_in_training_mads": float(shift) if np.isfinite(shift) else np.nan,
            "fraction_outside_training_iqr": outside,
            "scale_assessable": bool(assessable),
            "flagged": flagged,
            "reason": (
                "median shifted beyond tolerance" if flagged
                else ("training scale degenerate; shift not assessable" if not assessable else "")
            ),
        })
    return pd.DataFrame(rows)


def summarize_shift(shift_table: pd.DataFrame, tolerance: float = DEFAULT_SHIFT_TOLERANCE) -> dict:
    if not len(shift_table):
        return {"n_features_compared": 0, "n_features_flagged": 0,
                "flagged_features": [], "n_features_not_assessable": 0,
                "tolerance_in_training_mads": tolerance, "verdict": "not checked"}
    flagged = shift_table[shift_table["flagged"]]
    not_assessable = shift_table[~shift_table["scale_assessable"].astype(bool)]
    return {
        "n_features_compared": int(len(shift_table)),
        "n_features_flagged": int(len(flagged)),
        "flagged_features": list(flagged["feature"]),
        "n_features_not_assessable": int(len(not_assessable)),
        "not_assessable_features": list(not_assessable["feature"]),
        "tolerance_in_training_mads": tolerance,
        "verdict": (
            "close to training distribution"
            if not len(flagged)
            else "shifted; the shipped model is extrapolating on these features"
        ),
    }
