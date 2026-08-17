"""duddrop -- drop the low-quality cells that blur distinct cell types.

Ranks cells by how much they look like technical duds relative to their own
neighbourhood, using local QC deviations in three PC spaces plus CellBender's
posterior outputs, then flags the worst few percent.

    import duddrop
    result = duddrop.run(metadata, rna_pcs, mcg_pcs, cellbender_dir="…/cellbender")
    result.summary["n_dropped"]
    clean = adata[result.keep]

The shipped model was trained on one dataset (xBO350) and has not been validated
on another; `result.shift` reports whether this sample's predictors look like
the ones it was fit on. See README.md.
"""

from .features import CELLBENDER_FEATURES, FEATURE_NAMES, QC_FEATURES, build_features
from .cellbender import read_cellbender
from .model import TRAINING_PROVENANCE, call_duds, load_model, score_features
from .pipeline import DEFAULT_FRACTION, DudDropResult, run
from .shift import covariate_shift, summarize_shift

__version__ = "0.1.0"

__all__ = [
    "run", "DudDropResult", "DEFAULT_FRACTION",
    "build_features", "read_cellbender", "score_features", "call_duds", "load_model",
    "covariate_shift", "summarize_shift",
    "FEATURE_NAMES", "QC_FEATURES", "CELLBENDER_FEATURES", "TRAINING_PROVENANCE",
    "__version__",
]
