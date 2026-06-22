"""Glue between the scoring path and the two-tier cache.

Kept separate from ``api.py`` so the scoring orchestration stays readable
and the cache-key/serialization details live in one place. Everything
here is pure (no global state); the actual disk I/O is ``CacheStore``.

Two responsibilities:

1. Build the typed cache-key inputs (``PredictionCacheInputs`` /
   ``ScoreCacheInputs``) from a runner + bundle + config. The exact field
   set is the contract enforced by ``tests/integration/test_cache.py`` —
   mutating any one field must change the resulting key.
2. Serialize a ``PredictionBundle`` to/from the ``.npz`` + sidecar-JSON
   the prediction cache stores, so a second ``score()`` on the same video
   can skip the (expensive) TRIBE forward pass.
"""

from __future__ import annotations

import hashlib
import io
from typing import Any

import numpy as np

from cortex_score.cache.keys import (
    PredictionCacheInputs,
    ScoreCacheInputs,
    hash_canonical_config,
)
from cortex_score.schemas import PredictionBundle, SegmentMeta


def sha256_bytes(data: bytes) -> str:
    """SHA-256 (lowercase hex) of a byte string."""
    return hashlib.sha256(data).hexdigest()


def runner_fqcn(runner: object) -> str:
    """Fully-qualified class name of a runner (stable cache identity)."""
    cls = type(runner)
    return f"{cls.__module__}.{cls.__qualname__}"


def prediction_inputs_from_runner(
    runner: object,
    *,
    input_content_sha256: str,
) -> PredictionCacheInputs:
    """Build prediction-cache inputs for a ``score(video)`` call.

    Reads optional preprocessing/device attributes off the runner so the
    key reflects everything that would change the predictions, without
    coupling to any one runner class.
    """
    model_id = str(getattr(runner, "model_id", ""))
    model_revision = str(getattr(runner, "model_revision", ""))
    return PredictionCacheInputs(
        input_content_sha256=input_content_sha256,
        preprocessing_config_sha256=hash_canonical_config(
            {
                # Include mesh for symmetry with prediction_inputs_from_bundle:
                # a future non-fsaverage5 runner must not collide with an
                # fsaverage5 prediction cached under the same video + model.
                "mesh": getattr(runner, "mesh", "fsaverage5"),
                "tr_seconds": getattr(runner, "tr_seconds", None),
                "hrf_lag_seconds": getattr(runner, "hrf_lag_seconds", None),
            }
        ),
        runner_name=runner_fqcn(runner),
        model_id=model_id,
        model_revision=model_revision,
        # For the TRIBE runner the model weights revision and the pinned
        # TRIBE code commit coincide in one SHA; for an external runner
        # there is no separate code revision, so the model revision is the
        # best available stand-in.
        tribev2_code_revision=model_revision,
        device_settings_sha256=hash_canonical_config({"device": getattr(runner, "device", None)}),
    )


def prediction_inputs_from_bundle(
    bundle: PredictionBundle,
    *,
    runner_name: str,
) -> PredictionCacheInputs:
    """Build prediction-cache inputs for a bundle scored directly.

    Used by the CPU-only path (``score_from_predictions`` /
    ``score_from_prediction_bundle``) where there is no video file: the
    predictions themselves are the content-addressed input.
    """
    return PredictionCacheInputs(
        input_content_sha256=sha256_bytes(
            np.ascontiguousarray(bundle.vertex_predictions).tobytes()
        ),
        preprocessing_config_sha256=hash_canonical_config(
            {
                "mesh": bundle.mesh,
                "tr_seconds": bundle.tr_seconds,
                "hrf_lag_seconds": bundle.hrf_lag_seconds,
            }
        ),
        runner_name=runner_name,
        model_id=bundle.model_id,
        model_revision=bundle.model_revision,
        tribev2_code_revision=bundle.model_revision,
        device_settings_sha256=hash_canonical_config({}),
    )


def score_inputs(
    *,
    prediction_key: str,
    cortex_score_version: str,
    schema_version: str,
    atlas_sha256: str,
    yeo_atlas_sha256: str,
    network_groups_sha256: str,
    metrics_version: str,
    serialization_version: str,
    score_config: dict[str, Any],
) -> ScoreCacheInputs:
    """Build score-cache inputs.

    ``score_config`` carries every output-affecting scoring knob
    (normalization scope/epsilon/reference_id plus opt-in toggles like
    ``include_schaefer_parcels``). It is hashed into the
    ``normalization_config_sha256`` slot so any config change invalidates
    the cached score.
    """
    return ScoreCacheInputs(
        prediction_key=prediction_key,
        cortex_score_version=cortex_score_version,
        schema_version=schema_version,
        atlas_sha256=atlas_sha256,
        yeo_atlas_sha256=yeo_atlas_sha256,
        network_groups_sha256=network_groups_sha256,
        normalization_config_sha256=hash_canonical_config(score_config),
        metrics_version=metrics_version,
        serialization_version=serialization_version,
    )


# ---------------------------------------------------------------------
# PredictionBundle <-> cache blob
# ---------------------------------------------------------------------


def bundle_to_npz_bytes(bundle: PredictionBundle) -> bytes:
    """Serialize the bundle's prediction tensor to compressed ``.npz`` bytes."""
    buf = io.BytesIO()
    np.savez_compressed(buf, vertex_predictions=bundle.vertex_predictions)
    return buf.getvalue()


def bundle_meta(bundle: PredictionBundle) -> dict[str, Any]:
    """Sidecar metadata for a cached prediction (everything but the array)."""
    return {
        "mesh": bundle.mesh,
        "n_vertices": bundle.n_vertices,
        "tr_seconds": bundle.tr_seconds,
        "hrf_lag_seconds": bundle.hrf_lag_seconds,
        "model_id": bundle.model_id,
        "model_revision": bundle.model_revision,
        "source": bundle.source,
        "segments": [[s.index, s.start_s, s.end_s] for s in bundle.segments],
    }


def bundle_from_cache(npz_bytes: bytes, meta: dict[str, Any]) -> PredictionBundle:
    """Reconstruct a ``PredictionBundle`` from a cached ``.npz`` + metadata."""
    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as data:
        preds = np.ascontiguousarray(data["vertex_predictions"], dtype=np.float32)
    segments = tuple(
        SegmentMeta(index=int(idx), start_s=float(start), end_s=float(end))
        for idx, start, end in meta.get("segments", [])
    )
    return PredictionBundle(
        vertex_predictions=preds,
        mesh=meta["mesh"],
        n_vertices=int(meta["n_vertices"]),
        tr_seconds=float(meta["tr_seconds"]),
        hrf_lag_seconds=float(meta["hrf_lag_seconds"]),
        model_id=str(meta["model_id"]),
        model_revision=str(meta["model_revision"]),
        source=meta["source"],
        segments=segments,
    )
