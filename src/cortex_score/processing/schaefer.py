"""Per-Schaefer-400-parcel summary (opt-in detail).

This module is what makes the bundled Schaefer-400 data earn its place:
it aggregates vertices to the 400 Schaefer parcels, runs the shared
``processing.metrics`` over them, and tags each parcel with its parent
Yeo-17 network via the bundled Schaefer-400 -> Yeo-17 mapping. The default
5-network output never calls this; it is gated behind
``ScoreConfig(include_schaefer_parcels=True)``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from cortex_score.exceptions import AtlasMismatchError
from cortex_score.processing.metrics import compute_roi_metrics


def build_schaefer_summary(
    z_schaefer: npt.NDArray[np.float32],
    *,
    schaefer_labels: tuple[str, ...],
    schaefer_to_yeo: npt.NDArray[np.int64],
    yeo_labels: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Build per-parcel summary dicts from z-scored Schaefer-400 predictions.

    Args:
        z_schaefer: shape ``(T, n_parcels)``, float32. Each Schaefer parcel
            already z-scored within the clip.
        schaefer_labels: length-``n_parcels`` parcel labels.
        schaefer_to_yeo: shape ``(n_parcels,)``, int64. Parent Yeo-17
            network id per Schaefer parcel.
        yeo_labels: length-17 Yeo network labels, indexed by Yeo id.

    Returns:
        One dict per parcel (ordered by parcel id), each ready to build a
        ``SchaeferParcelScore``.

    Raises:
        AtlasMismatchError: if the parcel count, label count, and mapping
            length disagree, or a mapped Yeo id is out of range.
    """
    n_parcels = z_schaefer.shape[1]
    if not (len(schaefer_labels) == schaefer_to_yeo.shape[0] == n_parcels):
        msg = (
            f"Schaefer detail length mismatch: z_schaefer has {n_parcels} parcels, "
            f"{len(schaefer_labels)} labels, {schaefer_to_yeo.shape[0]} mapping entries"
        )
        raise AtlasMismatchError(msg)

    metrics = compute_roi_metrics(z_schaefer)

    summaries: list[dict[str, Any]] = []
    for i, m in enumerate(metrics):
        yeo_index = int(schaefer_to_yeo[i])
        if yeo_index < 0 or yeo_index >= len(yeo_labels):
            msg = (
                f"Schaefer parcel {i} maps to Yeo index {yeo_index}, outside [0, {len(yeo_labels)})"
            )
            raise AtlasMismatchError(msg)
        summaries.append(
            {
                "parcel_id": i,
                "label": schaefer_labels[i],
                "yeo_index": yeo_index,
                "yeo_label": yeo_labels[yeo_index],
                "mean_energy": m.mean_energy,
                "peak_energy": m.peak_energy,
                "temporal_volatility": m.temporal_volatility,
            }
        )
    return summaries
