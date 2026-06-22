"""Micro-benchmark: vertex->ROI aggregation, grouped vs naive loop.

Reproducible, dependency-free (numpy only). Run:

    python benchmarks/bench_aggregate.py

It compares the shipped ``aggregate_to_rois`` (stable-argsort grouping)
against the previous naive per-ROI boolean-mask loop on fsaverage5-sized
inputs, and asserts they are bit-identical. Numbers vary by machine; this
prints what *your* box measured rather than baking a figure into the docs.
"""

from __future__ import annotations

import time

import numpy as np

from cortex_score.processing.aggregate import aggregate_to_rois


def _reference_loop(preds: np.ndarray, vertex_to_roi: np.ndarray, n_rois: int) -> np.ndarray:
    out = np.zeros((preds.shape[0], n_rois), dtype=np.float32)
    for roi_id in range(n_rois):
        mask = vertex_to_roi == roi_id
        if mask.any():
            out[:, roi_id] = preds[:, mask].mean(axis=1, dtype=np.float32)
    return out


def _bench(n_rois: int, t: int, repeats: int = 50, seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    preds = rng.standard_normal((t, 20484)).astype(np.float32)
    v2r = rng.integers(-1, n_rois, size=20484).astype(np.int64)

    assert np.array_equal(
        aggregate_to_rois(preds, v2r, n_rois), _reference_loop(preds, v2r, n_rois)
    )

    def timeit(fn: object) -> float:
        start = time.perf_counter()
        for _ in range(repeats):
            fn(preds, v2r, n_rois)  # type: ignore[operator]
        return (time.perf_counter() - start) / repeats * 1e3

    grouped_ms = timeit(aggregate_to_rois)
    loop_ms = timeit(_reference_loop)
    print(
        f"n_rois={n_rois:>3} T={t:>3}: grouped={grouped_ms:6.2f} ms  "
        f"loop={loop_ms:6.2f} ms  speedup={loop_ms / grouped_ms:4.1f}x  (bit-identical)"
    )


def main() -> None:
    print("vertex->ROI aggregation micro-benchmark (fsaverage5, V=20484)")
    for n_rois, t in [(17, 6), (17, 60), (400, 6), (400, 60)]:
        _bench(n_rois, t)


if __name__ == "__main__":
    main()
