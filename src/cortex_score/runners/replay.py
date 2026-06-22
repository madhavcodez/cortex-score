"""A CPU-only ``PredictionRunner`` that replays predictions from a file.

``ReplayRunner`` lets you drive the **full** ``score(video, runner=...)``
orchestration — input hashing, PII-safe ``InputMeta``, provenance,
license restrictions, and the two-tier cache — without a GPU, torch, or
TRIBE installed. You hand it a ``(T, 20484)`` prediction tensor that was
computed by a real TRIBE run elsewhere (saved to ``.npy``/``.npz``), and
it returns that tensor as a ``PredictionBundle``.

Two real uses:

* **Replay / offline scoring.** Re-score predictions you already have
  through the exact same pipeline ``score()`` uses, so a CPU box and a
  GPU box produce byte-identical ``ScoreResult`` JSON.
* **Test seam.** It gives the headline ``score()`` path deterministic CI
  coverage that the GPU-only ``TribeV2Runner`` cannot.

The ``predict_video`` ``path`` argument is used only for provenance/cache
identity (its bytes are hashed by ``score()``); the predictions come from
the file handed to the constructor.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cortex_score.processing.validate import coerce_float32
from cortex_score.schemas import PredictionBundle, SegmentMeta


class ReplayRunner:
    """Replay a saved ``(T, 20484)`` prediction tensor as a bundle."""

    def __init__(
        self,
        predictions_path: str | Path,
        *,
        model_id: str = "facebook/tribev2",
        model_revision: str = "replay",
        tr_seconds: float = 1.0,
        hrf_lag_seconds: float = 5.0,
        segments: tuple[SegmentMeta, ...] = (),
    ) -> None:
        """Create a replay runner.

        Args:
            predictions_path: ``.npy`` (or ``.npz`` with a single array) of
                shape ``(T, n_vertices)`` on fsaverage5.
            model_id: model identity to record in provenance.
            model_revision: model revision to record in provenance. Use a
                full commit SHA when replaying a real TRIBE run; the
                ``"replay"`` default makes the synthetic origin explicit.
            tr_seconds: TR (seconds per segment) to record.
            hrf_lag_seconds: HRF lag (seconds) to record.
            segments: optional segment time bounds to attach.
        """
        self.predictions_path = Path(predictions_path)
        self.model_id = model_id
        self.model_revision = model_revision
        self.tr_seconds = tr_seconds
        self.hrf_lag_seconds = hrf_lag_seconds
        self.segments = segments

    def predict_video(self, path: Path) -> PredictionBundle:
        """Return the replayed predictions as a ``PredictionBundle``.

        ``path`` (the video) is unused for inference — it is hashed by
        ``score()`` for provenance and cache identity.
        """
        del path  # provenance/cache identity is the caller's concern
        loaded = np.load(self.predictions_path, allow_pickle=False)
        # np.load returns an ndarray for .npy and an NpzFile for .npz. The
        # ndarray check is stable across numpy versions (NpzFile's import
        # path is not), so branch on it rather than on the NpzFile type.
        if isinstance(loaded, np.ndarray):
            array = loaded
        else:
            with loaded as data:
                names = list(data.files)
                if len(names) != 1:
                    msg = (
                        f"ReplayRunner expected a single array in "
                        f"{self.predictions_path}, found {names}"
                    )
                    raise ValueError(msg)
                array = data[names[0]]

        preds = coerce_float32(array)
        if preds.ndim != 2:
            msg = (
                f"ReplayRunner: predictions must be 2D (T, V); got shape "
                f"{preds.shape} from {self.predictions_path}."
            )
            raise ValueError(msg)

        return PredictionBundle(
            vertex_predictions=preds,
            mesh="fsaverage5",
            n_vertices=int(preds.shape[1]),
            tr_seconds=self.tr_seconds,
            hrf_lag_seconds=self.hrf_lag_seconds,
            model_id=self.model_id,
            model_revision=self.model_revision,
            source="npy",
            segments=self.segments,
        )
