"""Unit tests for the Schaefer per-parcel summary builder."""

from __future__ import annotations

import numpy as np
import pytest

from cortex_score.exceptions import AtlasMismatchError
from cortex_score.processing.schaefer import build_schaefer_summary


def test_build_schaefer_summary_happy_path() -> None:
    z = np.array([[1.0, -2.0], [3.0, -4.0]], dtype=np.float32)
    out = build_schaefer_summary(
        z,
        schaefer_labels=("p0", "p1"),
        schaefer_to_yeo=np.array([0, 1], dtype=np.int64),
        yeo_labels=("VisCent", "VisPeri"),
    )
    assert [d["parcel_id"] for d in out] == [0, 1]
    assert out[0]["label"] == "p0"
    assert out[0]["yeo_label"] == "VisCent"
    assert out[1]["yeo_label"] == "VisPeri"
    assert all(d["mean_energy"] >= 0 and d["peak_energy"] >= 0 for d in out)


def test_build_schaefer_summary_length_mismatch_raises() -> None:
    z = np.zeros((3, 2), dtype=np.float32)
    with pytest.raises(AtlasMismatchError, match="length mismatch"):
        build_schaefer_summary(
            z,
            schaefer_labels=("only-one",),
            schaefer_to_yeo=np.array([0, 0], dtype=np.int64),
            yeo_labels=("VisCent",),
        )


def test_build_schaefer_summary_yeo_index_out_of_range_raises() -> None:
    z = np.zeros((3, 1), dtype=np.float32)
    with pytest.raises(AtlasMismatchError, match="outside"):
        build_schaefer_summary(
            z,
            schaefer_labels=("p0",),
            schaefer_to_yeo=np.array([5], dtype=np.int64),  # 5 >= len(yeo_labels)
            yeo_labels=("VisCent",),
        )
