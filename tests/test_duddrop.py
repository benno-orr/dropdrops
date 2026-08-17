"""Unit tests for duddrop's feature construction and calling rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from duddrop import features as F
from duddrop.model import call_duds


def _metadata(n=200, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.Index([f"cell{i}" for i in range(n)], name="barcode")
    return pd.DataFrame(
        {
            "txs": rng.lognormal(7, 0.5, n),
            "frags": rng.lognormal(12, 0.4, n),
            "frags_chrM": rng.lognormal(4, 0.6, n),
            "txs_pct_mt": rng.gamma(1.5, 0.2, n),
        },
        index=index,
    )


def _pcs(index, dims, seed):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(size=(len(index), dims)),
        index=index,
        columns=[f"PC_{i + 1}" for i in range(dims)],
    )


def test_feature_names_are_nineteen_and_ordered():
    assert len(F.FEATURE_NAMES) == 19
    assert len(F.QC_FEATURES) == 12
    assert len(F.CELLBENDER_FEATURES) == 7
    assert F.FEATURE_NAMES == F.QC_FEATURES + F.CELLBENDER_FEATURES
    assert len(set(F.FEATURE_NAMES)) == 19


def test_metric_frame_derives_nuclear_frags_and_mito_percentage():
    meta = _metadata(50)
    metrics = F.metric_frame(meta)
    expected_nuclear = np.log1p((meta["frags"] - meta["frags_chrM"]).clip(lower=0))
    expected_pct = np.log1p(100.0 * meta["frags_chrM"] / meta["frags"])
    assert np.allclose(metrics["nuclear_frags"], expected_nuclear)
    assert np.allclose(metrics["pct_mito_dna_frags"], expected_pct)


def test_metric_frame_rejects_metadata_it_cannot_use():
    with pytest.raises(ValueError, match="missing"):
        F.metric_frame(pd.DataFrame({"txs": [1.0, 2.0]}))


def test_deviation_is_zero_for_a_cell_matching_its_neighbourhood():
    # A cell equal to its neighbours' median must not look like an outlier.
    n = 60
    index = pd.Index([f"cell{i}" for i in range(n)], name="barcode")
    coords = _pcs(index, 5, seed=1)
    metrics = pd.DataFrame(
        {m: np.full(n, 3.0) for m in F.QC_DIRECTIONS}, index=index
    )
    out = F.space_deviations(coords, metrics, "rna", k=10)
    assert np.allclose(out.to_numpy(), 0.0)


def test_deviation_sign_marks_the_adverse_direction():
    n = 60
    index = pd.Index([f"cell{i}" for i in range(n)], name="barcode")
    coords = _pcs(index, 5, seed=2)
    metrics = pd.DataFrame({m: np.full(n, 3.0) for m in F.QC_DIRECTIONS}, index=index)
    # low transcripts and high mitochondrial fraction are both adverse
    metrics.iloc[0, metrics.columns.get_loc("txs")] = 0.0
    metrics.iloc[0, metrics.columns.get_loc("pct_mito_rna")] = 9.0
    out = F.space_deviations(coords, metrics, "rna", k=10)
    assert out["rna_low_txs_madz"].iloc[0] > 0
    assert out["rna_high_pct_mito_rna_madz"].iloc[0] > 0


def test_joint_coordinates_defaults_to_equal_modality_weighting():
    index = pd.Index([f"cell{i}" for i in range(30)], name="barcode")
    rna, mcg = _pcs(index, 4, 3), _pcs(index, 6, 4)
    joint = F.joint_coordinates(rna, mcg)
    assert joint.shape == (30, 10)
    assert list(joint.index) == list(index)


def test_joint_coordinates_uses_supplied_weights():
    index = pd.Index([f"cell{i}" for i in range(30)], name="barcode")
    rna, mcg = _pcs(index, 3, 5), _pcs(index, 3, 6)
    weights = pd.DataFrame(
        {"rna.weight": np.full(30, 1.0), "mcg.weight": np.zeros(30)}, index=index
    )
    joint = F.joint_coordinates(rna, mcg, weights)
    # zero mCG weight must zero out the mCG half
    assert np.allclose(joint.to_numpy()[:, 3:], 0.0)
    assert not np.allclose(joint.to_numpy()[:, :3], 0.0)


def test_build_features_returns_one_row_per_cell_in_order():
    meta = _metadata(80)
    rna, mcg = _pcs(meta.index, 10, 7), _pcs(meta.index, 8, 8)
    cb = pd.DataFrame(
        {
            "cellbender_cell_probability": np.full(80, 0.999),
            "cellbender_background_fraction": np.full(80, 0.03),
            "cellbender_cell_size": np.full(80, 1500.0),
            "cellbender_droplet_efficiency": np.full(80, 0.9),
            "cellbender_corrected_counts": np.full(80, 1200.0),
            "cellbender_raw_ambient_top_fraction": np.full(80, 0.36),
            "cellbender_raw_ambient_cosine": np.full(80, 0.45),
        },
        index=meta.index,
    )
    out = F.build_features(meta, rna, mcg, cb, k=15)
    assert list(out.columns) == F.FEATURE_NAMES
    assert list(out.index) == list(meta.index)


def test_build_features_keeps_cells_missing_a_modality():
    meta = _metadata(60)
    rna = _pcs(meta.index, 6, 9)
    mcg = _pcs(meta.index[:40], 6, 10)  # last 20 cells have no methylation
    cb = pd.DataFrame(
        {col: np.full(60, 1.0) for col, _ in F.CELLBENDER_DIRECT.values()},
        index=meta.index,
    )
    out = F.build_features(meta, rna, mcg, cb, k=10)
    assert len(out) == 60
    assert out["mcg_low_txs_madz"].iloc[:40].notna().all()
    assert out["mcg_low_txs_madz"].iloc[40:].isna().all()
    assert out["rna_low_txs_madz"].notna().all()


def test_call_duds_flags_the_requested_fraction_of_scorable_cells():
    score = pd.Series(np.linspace(0, 1, 100), index=[f"c{i}" for i in range(100)])
    call = call_duds(score, fraction=0.05)
    assert call.sum() == 5
    assert call.iloc[-5:].all()
    assert not call.iloc[:-5].any()


def test_call_duds_never_flags_unscorable_cells():
    score = pd.Series([np.nan] * 90 + list(np.linspace(0, 1, 10)),
                      index=[f"c{i}" for i in range(100)])
    call = call_duds(score, fraction=0.10)
    assert call.sum() == 1
    assert not call.iloc[:90].any()


def test_call_duds_rejects_a_nonsensical_fraction():
    score = pd.Series(np.linspace(0, 1, 10))
    for bad in (0.0, 1.0, -0.1, 2.0):
        with pytest.raises(ValueError, match="fraction"):
            call_duds(score, fraction=bad)


def test_safe_log1p_masks_the_invalid_domain_instead_of_warning():
    import warnings

    values = pd.Series([0.0, 10.0, -1.0, -5.0, np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = F.safe_log1p(values)
    assert out.iloc[0] == 0.0
    assert np.isclose(out.iloc[1], np.log1p(10.0))
    assert out.iloc[2:].isna().all()  # -1, -5 and NaN are all unscorable
