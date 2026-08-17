"""The nineteen predictors duddrop's model consumes.

Twelve are one-sided local MAD-z deviations of transcripts, nuclear fragments,
mitochondrial RNA percentage and mitochondrial DNA-fragment percentage, measured
against each cell's nearest neighbours in RNA-PC, mCG-PC and a modality-weighted
joint (WNN) PC space. Seven are CellBender posterior outputs passed straight
through.

The deviations answer "is this cell technically worse than the cells it sits
next to", which is what makes them comparable across samples of different depth.
The CellBender terms are mostly bounded fractions, which are comparable for the
same reason.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


SPACES = ("rna", "mcg", "wnn")

# metric -> +1 if a high value is adverse, -1 if a low value is adverse
QC_DIRECTIONS = {
    "txs": -1.0,
    "nuclear_frags": -1.0,
    "pct_mito_rna": 1.0,
    "pct_mito_dna_frags": 1.0,
}

QC_FEATURES = [
    f"{space}_{'low' if sign < 0 else 'high'}_{metric}_madz"
    for space in SPACES
    for metric, sign in QC_DIRECTIONS.items()
]

# CellBender output -> transform applied before the model sees it
CELLBENDER_DIRECT = {
    "direct_cb_cell_probability": ("cellbender_cell_probability", "identity"),
    "direct_cb_background_fraction": ("cellbender_background_fraction", "identity"),
    "direct_cb_log_cell_size": ("cellbender_cell_size", "log1p"),
    "direct_cb_droplet_efficiency": ("cellbender_droplet_efficiency", "identity"),
    "direct_cb_log_corrected_counts": ("cellbender_corrected_counts", "log1p"),
    "direct_cb_raw_ambient_top_fraction": ("cellbender_raw_ambient_top_fraction", "identity"),
    "direct_cb_raw_ambient_cosine": ("cellbender_raw_ambient_cosine", "identity"),
}

CELLBENDER_FEATURES = list(CELLBENDER_DIRECT)
FEATURE_NAMES = QC_FEATURES + CELLBENDER_FEATURES

REQUIRED_METADATA = ("txs", "nuclear_frags", "txs_pct_mt", "frags_pct_mt")


def safe_log1p(values: pd.Series) -> pd.Series:
    """log1p with the invalid domain masked rather than warned about.

    Every quantity we log here is a count, a size or a percentage, so a value
    at or below -1 means the input is corrupt rather than merely small. Mapping
    those to NaN makes the cell unscorable -- which is the honest outcome -- and
    keeps a malformed column from emitting numpy warnings mid-pipeline.
    """
    numeric = pd.to_numeric(values, errors="coerce")
    return np.log1p(numeric.where(numeric > -1))


def robust_scale(values: np.ndarray) -> float:
    """Global MAD, falling back to the standard deviation when it degenerates."""
    finite = values[np.isfinite(values)]
    if not len(finite):
        return 1.0
    center = np.median(finite)
    scale = 1.4826 * np.median(np.abs(finite - center))
    if not np.isfinite(scale) or scale <= 1e-8:
        scale = np.std(finite)
    return max(float(scale), 1e-8)


def robust_standardize(frame: pd.DataFrame) -> np.ndarray:
    x = frame.to_numpy(float)
    center = np.nanmedian(x, axis=0)
    mad = np.nanmedian(np.abs(x - center), axis=0)
    scale = np.where(mad > 1e-8, 1.4826 * mad, np.nanstd(x, axis=0))
    scale[~np.isfinite(scale) | (scale <= 1e-8)] = 1.0
    return (x - center) / scale


def leave_self_neighbors(z: np.ndarray, k: int) -> np.ndarray:
    """Indices of each row's k nearest neighbours, excluding the row itself."""
    if len(z) < 2:
        raise ValueError("need at least two cells to define a neighbourhood")
    actual_k = min(k, len(z) - 1)
    model = NearestNeighbors(n_neighbors=actual_k + 1, n_jobs=-1).fit(z)
    _, index_all = model.kneighbors(z)
    neighbor = np.empty((len(z), actual_k), dtype=int)
    for i in range(len(z)):
        keep = index_all[i] != i
        neighbor[i] = index_all[i, keep][:actual_k]
    return neighbor


def metric_frame(metadata: pd.DataFrame) -> pd.DataFrame:
    """log1p-transformed QC metrics, on the scale the deviations are measured on.

    `nuclear_frags` and `frags_pct_mt` are derived from `frags` and `frags_chrM`
    when they are not supplied directly, so a caller can pass either form.
    """
    meta = metadata.copy()
    if "nuclear_frags" not in meta and {"frags", "frags_chrM"} <= set(meta.columns):
        meta["nuclear_frags"] = (
            pd.to_numeric(meta["frags"], errors="coerce")
            - pd.to_numeric(meta["frags_chrM"], errors="coerce")
        ).clip(lower=0)
    if "frags_pct_mt" not in meta and {"frags", "frags_chrM"} <= set(meta.columns):
        total = pd.to_numeric(meta["frags"], errors="coerce")
        meta["frags_pct_mt"] = np.where(
            total > 0, 100.0 * pd.to_numeric(meta["frags_chrM"], errors="coerce") / total, np.nan
        )
    missing = [x for x in REQUIRED_METADATA if x not in meta.columns]
    if missing:
        raise ValueError(
            f"metadata is missing {missing}; supply them, or supply 'frags' and "
            "'frags_chrM' so nuclear_frags and frags_pct_mt can be derived"
        )
    return pd.DataFrame(
        {
            "txs": safe_log1p(meta["txs"]),
            "nuclear_frags": safe_log1p(meta["nuclear_frags"]),
            "pct_mito_rna": safe_log1p(meta["txs_pct_mt"]),
            "pct_mito_dna_frags": safe_log1p(meta["frags_pct_mt"]),
        },
        index=meta.index,
    )


def joint_coordinates(
    rna_pcs: pd.DataFrame,
    mcg_pcs: pd.DataFrame,
    modality_weights: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Modality-weighted concatenation of robust-scaled RNA and mCG PCs.

    With no weights the two modalities are given equal say, which reproduces
    Seurat's starting point when WNN weights are unavailable.
    """
    common = rna_pcs.dropna().index.intersection(mcg_pcs.dropna().index)
    if modality_weights is not None:
        common = common.intersection(modality_weights.dropna().index)
    if not len(common):
        return pd.DataFrame(index=pd.Index([], name=rna_pcs.index.name))
    rna = rna_pcs.loc[common]
    mcg = mcg_pcs.loc[common]
    if modality_weights is None:
        rw = np.full(len(common), 0.5)
        mw = np.full(len(common), 0.5)
    else:
        weights = modality_weights.loc[common]
        rna_column = next(c for c in weights.columns if "rna" in c.lower())
        mcg_column = next(c for c in weights.columns if "mcg" in c.lower())
        rw = weights[rna_column].clip(0, 1).to_numpy(float)
        mw = weights[mcg_column].clip(0, 1).to_numpy(float)
    coord = np.c_[
        np.sqrt(rw)[:, None] * robust_standardize(rna),
        np.sqrt(mw)[:, None] * robust_standardize(mcg),
    ]
    return pd.DataFrame(
        coord, index=common, columns=[f"joint_{i + 1}" for i in range(coord.shape[1])]
    )


def space_deviations(
    coordinates: pd.DataFrame,
    metrics: pd.DataFrame,
    prefix: str,
    k: int = 20,
    scale_floor_fraction: float = 0.25,
) -> pd.DataFrame:
    """One-sided local MAD-z deviations for one PC space."""
    names = coordinates.index
    neighbor = leave_self_neighbors(robust_standardize(coordinates), k)
    out = pd.DataFrame(index=names)
    for metric, sign in QC_DIRECTIONS.items():
        values = metrics.loc[names, metric].to_numpy(float)
        neighbor_values = values[neighbor]
        center = np.nanmedian(neighbor_values, axis=1)
        local_mad = 1.4826 * np.nanmedian(
            np.abs(neighbor_values - center[:, None]), axis=1
        )
        local_mad = np.maximum(local_mad, scale_floor_fraction * robust_scale(values))
        tail = "low" if sign < 0 else "high"
        out[f"{prefix}_{tail}_{metric}_madz"] = sign * (values - center) / local_mad
    return out


def cellbender_frame(cellbender: pd.DataFrame) -> pd.DataFrame:
    """CellBender outputs, transformed but otherwise passed straight through."""
    missing = [
        column for column, _ in CELLBENDER_DIRECT.values() if column not in cellbender.columns
    ]
    if missing:
        raise ValueError(f"CellBender table is missing {missing}")
    out = {}
    for name, (column, transform) in CELLBENDER_DIRECT.items():
        values = pd.to_numeric(cellbender[column], errors="coerce")
        out[name] = safe_log1p(values) if transform == "log1p" else values
    return pd.DataFrame(out, index=cellbender.index).replace([np.inf, -np.inf], np.nan)


def build_features(
    metadata: pd.DataFrame,
    rna_pcs: pd.DataFrame,
    mcg_pcs: pd.DataFrame,
    cellbender: pd.DataFrame,
    modality_weights: pd.DataFrame | None = None,
    k: int = 20,
    scale_floor_fraction: float = 0.25,
) -> pd.DataFrame:
    """The full 19-column predictor matrix, indexed by barcode.

    Cells missing a modality are left as NaN in that space's columns rather than
    dropped, so the caller keeps a row per input cell and decides what to do.
    """
    metrics = metric_frame(metadata)
    complete = metrics.notna().all(axis=1)
    spaces = {
        "rna": rna_pcs.dropna(),
        "mcg": mcg_pcs.dropna(),
        "wnn": joint_coordinates(rna_pcs, mcg_pcs, modality_weights),
    }
    features = pd.DataFrame(index=metadata.index)
    for prefix, coordinates in spaces.items():
        usable = coordinates.index.intersection(metrics.index[complete])
        if len(usable) < 2:
            for metric, sign in QC_DIRECTIONS.items():
                tail = "low" if sign < 0 else "high"
                features[f"{prefix}_{tail}_{metric}_madz"] = np.nan
            continue
        features = features.join(
            space_deviations(
                coordinates.loc[usable], metrics, prefix, k, scale_floor_fraction
            ),
            how="left",
        )
    features = features.join(cellbender_frame(cellbender), how="left")
    return features.reindex(columns=FEATURE_NAMES)
