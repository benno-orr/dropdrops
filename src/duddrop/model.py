"""The shipped model, and what it is and is not.

The bundled random forest was trained on xBO350 (adult mouse brain, slide-tags
RNA + mCG) under a weakly supervised scheme: high-quality anchors were coherent
biological-core cells, low-quality anchors were non-core cells in the top 5% of
a transparent technical-bridge harm target, and the ambiguous middle was left
out of training and scored afterwards.

Its output is a *ranking* score. It is not a calibrated probability, and its
absolute value has no fixed meaning across samples -- which is why duddrop culls
a fraction of the ranking rather than thresholding the score.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    import joblib
except ImportError:  # pragma: no cover
    joblib = None

from .features import FEATURE_NAMES


DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_MODEL = DATA_DIR / "duddrop_rf_xBO350.joblib"
DEFAULT_REFERENCE = DATA_DIR / "training_reference.csv"

TRAINING_PROVENANCE = {
    "dataset": "xBO350",
    "tissue": "adult mouse brain",
    "assay": "slide-tags multiome (RNA + mCG)",
    "n_cells_scored": 3806,
    "n_high_quality_anchors": 1454,
    "n_low_quality_anchors": 189,
    "architecture": "random forest, 250 trees, entropy, min_samples_leaf 5",
    "feature_set": "local_pc_cellbender_direct (19 predictors)",
    "benchmark_at_5_percent": {
        "parent_type_separation_gain": 0.0894,
        "fine_module_separation_gain": 0.0154,
        "high_confidence_core_cells_removed": 0,
        "minimum_core_type_retention": 1.0,
    },
    "validated_on": ["xBO350"],
    "not_yet_validated_on": "any other sample",
}


def load_model(path: str | Path | None = None):
    if joblib is None:
        raise ImportError("loading the model requires joblib")
    path = Path(path) if path is not None else DEFAULT_MODEL
    if not path.exists():
        raise FileNotFoundError(
            f"model not found at {path}; the package data may not have been installed"
        )
    bundle = joblib.load(path)
    names = list(bundle.get("feature_names", FEATURE_NAMES))
    if names != FEATURE_NAMES:
        raise ValueError(
            "bundled model expects different features than this duddrop version:\n"
            f"  model: {names}\n  package: {FEATURE_NAMES}"
        )
    return bundle


def score_features(features: pd.DataFrame, bundle=None) -> pd.Series:
    """Per-cell dud score. Higher means more likely to be harming separation."""
    bundle = bundle if bundle is not None else load_model()
    model = bundle["model"]
    x = features.reindex(columns=FEATURE_NAMES).apply(pd.to_numeric, errors="coerce")
    complete = x.notna().all(axis=1)
    score = pd.Series(np.nan, index=features.index, name="duddrop_score")
    if complete.any():
        score.loc[complete] = model.predict_proba(x.loc[complete])[:, 1]
    return score


def call_duds(score: pd.Series, fraction: float = 0.05) -> pd.Series:
    """Flag the worst `fraction` of scorable cells.

    A fraction of the ranking, not a score threshold: the score is a ranking
    statistic whose scale is not stable across samples. Unscorable cells (any
    missing feature) are never flagged -- absence of evidence is not evidence of
    a dud.
    """
    if not 0 < fraction < 1:
        raise ValueError("fraction must lie strictly between zero and one")
    scorable = score.dropna()
    call = pd.Series(False, index=score.index, name="duddrop_call")
    if not len(scorable):
        return call
    n_remove = int(np.ceil(fraction * len(scorable)))
    call.loc[scorable.nlargest(n_remove).index] = True
    return call
