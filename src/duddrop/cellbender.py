"""Read the CellBender outputs duddrop needs out of a CellBender run directory.

Only `cellbender_output.h5` is required. The original 10x raw matrix supplies
the two ambient-profile similarity terms; it is discovered from the CellBender
log or the sibling Cell Ranger `outs/` directory, and if it cannot be found
those two columns come back as NaN rather than failing the run.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import h5py
except ImportError:  # pragma: no cover - exercised only without h5py
    h5py = None


LATENTS = {
    "cell_probability": "cellbender_cell_probability",
    "background_fraction": "cellbender_background_fraction",
    "cell_size": "cellbender_cell_size",
    "droplet_efficiency": "cellbender_droplet_efficiency",
}


def _decode(values: np.ndarray) -> np.ndarray:
    return np.asarray(
        [x.decode() if isinstance(x, (bytes, np.bytes_)) else str(x) for x in values],
        dtype=object,
    )


def find_raw_input(directory: Path) -> Path | None:
    """The uncorrected 10x matrix CellBender was run on, if it can be located."""
    log = directory / "cellbender_output.log"
    if log.exists():
        text = log.read_text(errors="replace")
        for hit in re.findall(r"--input\s+(?:'([^']+)'|\"([^\"]+)\"|(\S+))", text):
            value = next((part for part in hit if part), "")
            if value and Path(value).exists():
                return Path(value)
    for candidate in (
        directory.parent / "outs" / "raw_feature_bc_matrix.h5",
        directory / "raw_feature_bc_matrix.h5",
    ):
        if candidate.exists():
            return candidate
    return None


def _column_summaries(
    h5, requested: np.ndarray, ambient: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    group = h5["matrix"]
    lookup = {barcode: i for i, barcode in enumerate(_decode(group["barcodes"][:]))}
    positions = np.asarray([lookup.get(x, -1) for x in requested], dtype=np.int64)
    total = np.full(len(requested), np.nan)
    ambient_fraction = np.full(len(requested), np.nan)
    ambient_cosine = np.full(len(requested), np.nan)
    indptr = group["indptr"][:]
    data, indices = group["data"], group["indices"]
    if ambient is not None:
        ambient = np.asarray(ambient, dtype=float)
        ambient = ambient / max(ambient.sum(), 1e-12)
        order = np.argsort(ambient)[::-1]
        top = np.zeros(len(ambient), dtype=bool)
        top[order[np.cumsum(ambient[order]) <= 0.5]] = True
        if not top.any():
            top[order[0]] = True
        ambient_norm = np.linalg.norm(ambient)
    for out_i, col_i in enumerate(positions):
        if col_i < 0:
            continue
        lo, hi = int(indptr[col_i]), int(indptr[col_i + 1])
        values = np.asarray(data[lo:hi], dtype=float)
        features = np.asarray(indices[lo:hi], dtype=np.int64)
        denom = values.sum()
        total[out_i] = denom
        if ambient is not None and denom > 0 and len(values):
            ambient_fraction[out_i] = values[top[features]].sum() / denom
            ambient_cosine[out_i] = np.dot(values, ambient[features]) / max(
                np.linalg.norm(values) * ambient_norm, 1e-12
            )
    return total, ambient_fraction, ambient_cosine


def read_cellbender(cellbender_dir: str | Path, barcodes) -> pd.DataFrame:
    """CellBender outputs for `barcodes`, indexed in the order given."""
    if h5py is None:
        raise ImportError("reading CellBender output requires h5py")
    directory = Path(cellbender_dir).resolve()
    output_h5 = directory / "cellbender_output.h5"
    if not output_h5.exists():
        raise FileNotFoundError(f"missing {output_h5}")
    requested = np.asarray([str(x) for x in barcodes], dtype=object)
    out = pd.DataFrame(index=pd.Index(requested, name="barcode"))

    with h5py.File(output_h5, "r") as h5:
        all_barcodes = _decode(h5["matrix/barcodes"][:])
        latent_index = np.asarray(
            h5["droplet_latents/barcode_indices_for_latents"][:], dtype=np.int64
        )
        lookup = pd.Series(np.arange(len(latent_index)), index=all_barcodes[latent_index])
        take = lookup.reindex(requested).to_numpy()
        found = np.isfinite(take)
        out["cellbender_analyzed"] = found
        for source, dest in LATENTS.items():
            values = np.full(len(requested), np.nan)
            values[found] = h5[f"droplet_latents/{source}"][:][take[found].astype(int)]
            out[dest] = values
        ambient = np.asarray(h5["global_latents/ambient_expression"][:], dtype=float)
        corrected, _, _ = _column_summaries(h5, requested)
        out["cellbender_corrected_counts"] = corrected

    raw_h5 = find_raw_input(directory)
    if raw_h5 is None:
        out["cellbender_raw_ambient_top_fraction"] = np.nan
        out["cellbender_raw_ambient_cosine"] = np.nan
    else:
        with h5py.File(raw_h5, "r") as h5:
            _, top_fraction, cosine = _column_summaries(h5, requested, ambient=ambient)
        out["cellbender_raw_ambient_top_fraction"] = top_fraction
        out["cellbender_raw_ambient_cosine"] = cosine
    return out
