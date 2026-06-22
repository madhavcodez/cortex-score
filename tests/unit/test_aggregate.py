"""Unit + property tests for vertex/ROI aggregation."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from cortex_score.processing.aggregate import aggregate_to_rois


def _reference_loop(preds: np.ndarray, vertex_to_roi: np.ndarray, n_rois: int) -> np.ndarray:
    """Naive per-ROI boolean-mask mean — the implementation aggregate_to_rois
    replaced. Kept here as the equivalence oracle for the grouped version."""
    out = np.zeros((preds.shape[0], n_rois), dtype=np.float32)
    for roi_id in range(n_rois):
        mask = vertex_to_roi == roi_id
        if mask.any():
            out[:, roi_id] = preds[:, mask].mean(axis=1, dtype=np.float32)
    return out


def test_aggregate_basic_mean_invariant() -> None:
    # 4 vertices: roi 0 -> verts 0,1; roi 1 -> verts 2,3.
    preds = np.array(
        [
            [1.0, 3.0, 5.0, 7.0],
            [2.0, 4.0, 6.0, 8.0],
        ],
        dtype=np.float32,
    )
    v2r = np.array([0, 0, 1, 1], dtype=np.int64)
    out = aggregate_to_rois(preds, v2r, n_rois=2)
    np.testing.assert_array_almost_equal(out, np.array([[2.0, 6.0], [3.0, 7.0]]))


def test_aggregate_medial_wall_dropped() -> None:
    preds = np.array([[1.0, 99.0, 3.0]], dtype=np.float32)
    v2r = np.array([0, -1, 1], dtype=np.int64)  # vertex 1 is medial wall
    out = aggregate_to_rois(preds, v2r, n_rois=2)
    np.testing.assert_array_equal(out, np.array([[1.0, 3.0]]))


def test_aggregate_empty_roi_returns_zero() -> None:
    preds = np.array([[1.0, 2.0]], dtype=np.float32)
    v2r = np.array([0, 0], dtype=np.int64)  # both vertices map to roi 0; roi 1 empty
    out = aggregate_to_rois(preds, v2r, n_rois=2)
    np.testing.assert_array_equal(out, np.array([[1.5, 0.0]]))


def test_aggregate_shape_mismatch_raises() -> None:
    preds = np.zeros((1, 10), dtype=np.float32)
    v2r = np.zeros(5, dtype=np.int64)
    with pytest.raises(ValueError, match="does not match"):
        aggregate_to_rois(preds, v2r, n_rois=1)


def test_aggregate_ndim_validation() -> None:
    preds = np.zeros(10, dtype=np.float32)  # 1D
    v2r = np.zeros(10, dtype=np.int64)
    with pytest.raises(ValueError, match="must be 2D"):
        aggregate_to_rois(preds, v2r, n_rois=1)


def test_aggregate_vertex_to_roi_must_be_1d() -> None:
    preds = np.zeros((1, 4), dtype=np.float32)
    v2r = np.zeros((2, 2), dtype=np.int64)  # 2D
    with pytest.raises(ValueError, match="must be 1D"):
        aggregate_to_rois(preds, v2r, n_rois=1)


def test_aggregate_all_medial_wall_returns_zeros() -> None:
    """Every vertex is medial wall (-1) -> all-zero ROI output."""
    preds = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    v2r = np.array([-1, -1, -1], dtype=np.int64)
    out = aggregate_to_rois(preds, v2r, n_rois=2)
    np.testing.assert_array_equal(out, np.zeros((1, 2), dtype=np.float32))


def test_aggregate_id_out_of_range_raises() -> None:
    preds = np.zeros((1, 4), dtype=np.float32)
    v2r = np.array([0, 1, 5, 0], dtype=np.int64)  # 5 >= n_rois
    with pytest.raises(ValueError, match="outside"):
        aggregate_to_rois(preds, v2r, n_rois=2)


# ---- Property tests ----------------------------------------------------


@given(
    seed=st.integers(min_value=0, max_value=5_000),
    n_rois=st.integers(min_value=1, max_value=40),
    v=st.integers(min_value=4, max_value=300),
    t=st.integers(min_value=1, max_value=8),
)
@settings(max_examples=60, deadline=2000)
def test_aggregate_grouped_matches_reference_loop(seed: int, n_rois: int, v: int, t: int) -> None:
    """The grouped implementation must be BIT-IDENTICAL to the naive
    per-ROI boolean-mask loop it replaced, including dropped medial-wall
    (-1) vertices and empty ROIs returning 0.0."""
    rng = np.random.default_rng(seed)
    preds = rng.standard_normal((t, v)).astype(np.float32)
    # Assign each vertex to an ROI in [-1, n_rois) so some are medial wall
    # and some ROIs may end up empty.
    v2r = rng.integers(-1, n_rois, size=v).astype(np.int64)
    expected = _reference_loop(preds, v2r, n_rois)
    actual = aggregate_to_rois(preds, v2r, n_rois)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.slow
def test_aggregate_scales_to_schaefer400() -> None:
    """Micro-benchmark / scale check: the 400-ROI path stays correct
    (bit-identical to the reference loop) at fsaverage5 size. Timing is
    reported by benchmarks/bench_aggregate.py, not asserted here (wall
    clock is too flaky for CI)."""
    rng = np.random.default_rng(7)
    preds = rng.standard_normal((30, 20484)).astype(np.float32)
    v2r = rng.integers(-1, 400, size=20484).astype(np.int64)
    np.testing.assert_array_equal(
        aggregate_to_rois(preds, v2r, 400), _reference_loop(preds, v2r, 400)
    )


@given(
    t=st.integers(min_value=1, max_value=20),
    fill=st.floats(
        min_value=-100.0,
        max_value=100.0,
        allow_nan=False,
        allow_infinity=False,
        width=32,
    ),
)
@settings(max_examples=50, deadline=2000)
def test_aggregate_constant_input_returns_constant_per_roi(t: int, fill: float) -> None:
    """If every vertex carries the same value, every non-empty ROI mean
    equals that value (exactly)."""
    v = 12
    preds = np.full((t, v), fill, dtype=np.float32)
    v2r = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=np.int64)
    out = aggregate_to_rois(preds, v2r, n_rois=3)
    np.testing.assert_array_equal(out, np.full((t, 3), np.float32(fill)))


@given(perm_seed=st.integers(min_value=0, max_value=10_000))
@settings(max_examples=25, deadline=2000)
def test_aggregate_invariant_to_vertex_order_within_roi(perm_seed: int) -> None:
    """Permuting vertices that share an ROI must not change the ROI mean."""
    rng = np.random.default_rng(perm_seed)
    v = 16
    preds = rng.standard_normal((3, v)).astype(np.float32)
    # All 16 vertices go to ROI 0 -> mean is invariant to any permutation.
    v2r = np.zeros(v, dtype=np.int64)
    perm = rng.permutation(v)
    out_a = aggregate_to_rois(preds, v2r, n_rois=1)
    out_b = aggregate_to_rois(preds[:, perm], v2r, n_rois=1)
    np.testing.assert_array_almost_equal(out_a, out_b, decimal=5)
