"""One call from inputs to a keep/drop decision."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .cellbender import read_cellbender
from .features import FEATURE_NAMES, build_features
from .model import TRAINING_PROVENANCE, call_duds, load_model, score_features
from .shift import covariate_shift, summarize_shift


DEFAULT_FRACTION = 0.05


@dataclass
class DudDropResult:
    """Per-cell decisions plus everything needed to judge whether to trust them."""

    decisions: pd.DataFrame
    features: pd.DataFrame
    shift: pd.DataFrame
    summary: dict = field(default_factory=dict)

    @property
    def keep(self) -> pd.Index:
        return self.decisions.index[self.decisions["duddrop_keep"]]

    @property
    def dropped(self) -> pd.Index:
        return self.decisions.index[self.decisions["duddrop_call"]]

    def __repr__(self) -> str:  # pragma: no cover - convenience only
        s = self.summary
        return (
            f"<DudDropResult {s.get('n_dropped', 0)} dropped / "
            f"{s.get('n_cells', 0)} cells, "
            f"{s.get('n_unscorable', 0)} unscorable, "
            f"shift: {s.get('shift', {}).get('verdict', 'unknown')}>"
        )


def run(
    metadata: pd.DataFrame,
    rna_pcs: pd.DataFrame,
    mcg_pcs: pd.DataFrame,
    cellbender_dir: str | Path | None = None,
    cellbender: pd.DataFrame | None = None,
    modality_weights: pd.DataFrame | None = None,
    fraction: float = DEFAULT_FRACTION,
    k: int = 20,
    model_path: str | Path | None = None,
    check_shift: bool = True,
) -> DudDropResult:
    """Score every cell and flag the worst `fraction` of them.

    Either `cellbender_dir` (a CellBender run directory) or `cellbender` (an
    already-read table) must be given.
    """
    if cellbender is None:
        if cellbender_dir is None:
            raise ValueError("supply either cellbender_dir or cellbender")
        cellbender = read_cellbender(cellbender_dir, metadata.index)
    cellbender = cellbender.reindex(metadata.index)

    features = build_features(
        metadata=metadata, rna_pcs=rna_pcs, mcg_pcs=mcg_pcs,
        cellbender=cellbender, modality_weights=modality_weights, k=k,
    )
    bundle = load_model(model_path)
    score = score_features(features, bundle)
    call = call_duds(score, fraction)

    decisions = pd.DataFrame(
        {
            "duddrop_score": score,
            "duddrop_call": call,
            "duddrop_keep": ~call,
            "duddrop_scorable": score.notna(),
        },
        index=metadata.index,
    )

    shift = covariate_shift(features) if check_shift else pd.DataFrame()
    summary = {
        "n_cells": int(len(decisions)),
        "n_scorable": int(decisions["duddrop_scorable"].sum()),
        "n_unscorable": int((~decisions["duddrop_scorable"]).sum()),
        "n_dropped": int(decisions["duddrop_call"].sum()),
        "n_kept": int(decisions["duddrop_keep"].sum()),
        "requested_fraction": fraction,
        "training": TRAINING_PROVENANCE,
    }
    if check_shift and len(shift):
        summary["shift"] = summarize_shift(shift)
    return DudDropResult(decisions=decisions, features=features, shift=shift, summary=summary)
