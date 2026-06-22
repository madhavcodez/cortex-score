"""Opt-in Schaefer-400 per-parcel detail (SCHEMA_VERSION 1.1).

This is the feature that legitimizes shipping the Schaefer-400 vertex map,
the Schaefer-400 -> Yeo-17 mapping, and ``processing.metrics``: all three
are exercised here and nowhere else on the default path.
"""

from __future__ import annotations

import numpy as np

from cortex_score import score_from_predictions
from cortex_score.api import ScoreConfig
from cortex_score.atlas import load_schaefer400, load_schaefer400_to_yeo17, load_yeo17
from cortex_score.cache import CacheStore


def _preds(t: int = 6, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((t, 20484)).astype(np.float32)


def test_schaefer_detail_absent_by_default() -> None:
    result = score_from_predictions(_preds(), model_revision="m")
    assert result.schaefer is None


def test_schaefer_detail_opt_in_shape() -> None:
    result = score_from_predictions(
        _preds(), model_revision="m", config=ScoreConfig(include_schaefer_parcels=True)
    )
    assert result.schaefer is not None
    assert result.schaefer.n_parcels == 400
    assert len(result.schaefer.parcels) == 400
    assert [p.parcel_id for p in result.schaefer.parcels] == list(range(400))
    valid_yeo = set(load_yeo17().parcel_labels)
    assert all(p.yeo_label in valid_yeo for p in result.schaefer.parcels)
    assert all(
        p.mean_energy >= 0 and p.peak_energy >= 0 and p.temporal_volatility >= 0
        for p in result.schaefer.parcels
    )


def test_schaefer_parcel_labels_match_bundled_mapping() -> None:
    s2y = load_schaefer400_to_yeo17()
    yeo_labels = load_yeo17().parcel_labels
    schaefer_labels = load_schaefer400().parcel_labels
    result = score_from_predictions(
        _preds(), model_revision="m", config=ScoreConfig(include_schaefer_parcels=True)
    )
    assert result.schaefer is not None
    for i in (0, 199, 399):
        parcel = result.schaefer.parcels[i]
        assert parcel.label == schaefer_labels[i]
        assert parcel.yeo_index == int(s2y[i])
        assert parcel.yeo_label == yeo_labels[int(s2y[i])]


def test_default_networks_unchanged_by_schaefer_flag() -> None:
    """The 5-network rollup is byte-identical whether or not the flag is set."""
    off = score_from_predictions(_preds(seed=5), model_revision="m")
    on = score_from_predictions(
        _preds(seed=5), model_revision="m", config=ScoreConfig(include_schaefer_parcels=True)
    )
    assert [n.model_dump() for n in off.networks] == [n.model_dump() for n in on.networks]


def test_schaefer_flag_is_part_of_cache_key() -> None:
    preds = _preds(seed=6)
    score_from_predictions(preds, model_revision="m")  # flag off
    score_from_predictions(
        preds, model_revision="m", config=ScoreConfig(include_schaefer_parcels=True)
    )  # flag on -> distinct score-cache entry
    assert CacheStore().info()["scores_count"] == 2


def test_schaefer_temporal_volatility_zero_for_single_segment() -> None:
    """T=1 -> diff() has no rows -> volatility is 0 for every parcel
    (exercises the compute_roi_metrics T<2 branch through the wired path)."""
    result = score_from_predictions(
        _preds(t=1), model_revision="m", config=ScoreConfig(include_schaefer_parcels=True)
    )
    assert result.schaefer is not None
    assert all(p.temporal_volatility == 0.0 for p in result.schaefer.parcels)
