"""High-level API.

Three entry points, ordered from strictest to friendliest:

1. ``score_from_prediction_bundle(bundle)`` — type-safe, no kwargs.
   Use when you already have a validated ``PredictionBundle``.
2. ``score_from_predictions(preds, *, mesh, tr_seconds, ...)`` — the
   common case for CPU-only users who have a NumPy prediction tensor
   from somewhere else (their own TRIBE run, an .npy file). Forces
   them to declare the scientific assumptions up front.
3. ``score(video_path, *, runner=None)`` — full pipeline. Lazy-loads a
   TRIBE v2 runner unless one is supplied.

Plus ``CortexScorer`` — a small class for batch workflows that want to
load a runner once and score many clips.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

from cortex_score.atlas import (
    AtlasAssets,
    load_manifest,
    load_schaefer400,
    load_schaefer400_to_yeo17,
    load_yeo17,
)
from cortex_score.cache import CacheStore, prediction_cache_key, score_cache_key
from cortex_score.cache.integration import (
    bundle_from_cache,
    bundle_meta,
    bundle_to_npz_bytes,
    prediction_inputs_from_bundle,
    prediction_inputs_from_runner,
    score_inputs,
)
from cortex_score.exceptions import UnsupportedMeshError
from cortex_score.processing.aggregate import aggregate_to_rois
from cortex_score.processing.metrics import METRICS_VERSION
from cortex_score.processing.networks import build_network_summary
from cortex_score.processing.normalize import DEFAULT_EPS, zscore_within_atlas
from cortex_score.processing.schaefer import build_schaefer_summary
from cortex_score.processing.validate import (
    coerce_float32,
    validate_predictions_against_mesh,
)
from cortex_score.runners.base import PredictionRunner
from cortex_score.schemas import (
    SCHEMA_VERSION,
    SERIALIZATION_VERSION,
    AtlasMeta,
    InputMeta,
    NetworkScore,
    NormalizationMeta,
    NormalizationScope,
    PredictionBundle,
    SchaeferDetail,
    SchaeferParcelScore,
    ScoreResult,
    ScoreWarning,
    SegmentMeta,
    TimingMeta,
    _detect_torch_environment,
    build_provenance,
    compute_result_id,
    default_tribev2_license_restrictions,
    utc_now,
)
from cortex_score.version import __version__ as _CORTEX_SCORE_VERSION  # noqa: N812

_PredictionSource = Literal["tribev2", "npy", "remote", "unknown"]


@dataclass(frozen=True)
class ScoreConfig:
    """Tweakable scoring knobs.

    Stays small on purpose — anything that affects scientific output is
    recorded into ``ScoreResult`` for provenance, and any new knob
    requires bumping ``METRICS_VERSION`` or ``SCHEMA_VERSION``.

    Attributes:
        normalization_scope: how the z-score is computed. Default is
            ``"within_video"`` (the only scientifically meaningful value
            in v0.1).
        reference_id: cross-clip reference identifier when
            ``normalization_scope == "reference_distribution"``. None
            for within-video.
        epsilon: ridge for the z-score std denominator.
        include_absolute_path: when True, ``score()`` records the
            input's absolute filesystem path in ``ScoreResult.input.absolute_path``.
            Default False because that path embeds the local
            filesystem layout and username — info that does not belong
            in a shareable JSON artifact. The basename is always
            recorded in ``input.filename`` regardless.
        warnings: caller-supplied warnings to merge into
            ``ScoreResult.warnings``.
        use_cache: when True (default), read/write the two-tier on-disk
            cache. ``score()`` reuses a cached TRIBE forward pass on the
            same video (prediction cache) and a cached ``ScoreResult`` on
            identical scoring inputs (score cache); the CPU-only paths use
            the score cache only.
        refresh: when True, ignore any cached entry and recompute,
            overwriting the cache. Implies a write but not a read.
        cache_dir: override the cache root for this call. ``None`` uses the
            cross-platform default (``CORTEX_SCORE_CACHE_DIR`` env var or
            the platform cache dir).
        include_schaefer_parcels: when True, also compute the opt-in
            per-Schaefer-400-parcel detail (``ScoreResult.schaefer``). The
            default 5-network output is unchanged; this only adds the
            ``schaefer`` sub-object. It is part of the score-cache key, so
            toggling it invalidates a cached score.
    """

    normalization_scope: NormalizationScope = "within_video"
    reference_id: str | None = None
    epsilon: float = DEFAULT_EPS
    include_absolute_path: bool = False
    warnings: tuple[ScoreWarning, ...] = field(default_factory=tuple)
    use_cache: bool = True
    refresh: bool = False
    cache_dir: Path | None = None
    include_schaefer_parcels: bool = False


def score_from_prediction_bundle(
    bundle: PredictionBundle,
    *,
    config: ScoreConfig | None = None,
    input_meta: InputMeta | None = None,
    _prediction_key: str | None = None,
) -> ScoreResult:
    """Score a validated ``PredictionBundle``.

    This is the type-safe entry point. The bundle already carries every
    piece of metadata the scoring path needs (mesh, TR, HRF lag, model
    id + revision); no kwargs are required.

    Args:
        bundle: the validated prediction bundle.
        config: optional scoring configuration (default = within-video
            z-score, full timeseries).
        input_meta: optional ``InputMeta`` to embed in the result. If
            None, an empty ``InputMeta`` is used (matches direct
            "I have predictions, I don't have the source file" case).
        _prediction_key: internal. When ``score()`` has already derived a
            video-content prediction-cache key, it threads it through so
            the score cache stays consistent with the prediction cache.
            Left ``None`` on the direct CPU path, where the key is derived
            from the prediction tensor itself.

    Returns:
        A ``ScoreResult`` ready to serialize to JSON.
    """
    config = config or ScoreConfig()
    input_meta = input_meta or InputMeta()

    schaefer = load_schaefer400()
    yeo = load_yeo17()
    manifest = load_manifest()

    # Defensive: re-validate even though PredictionBundle's __post_init__
    # already checked shape. This catches the case where a caller built
    # a bundle with a mesh string that does not match the bundled atlas
    # vertex count.
    validate_predictions_against_mesh(
        bundle.vertex_predictions,
        mesh=bundle.mesh,
        expected_n_vertices=schaefer.vertex_to_parcel.shape[0],
    )

    network_groups_sha = manifest.file_shas["network_groups.json"]

    # ---- score-cache lookup ------------------------------------------
    # Identical scoring inputs (predictions + atlas + config + version
    # pins) return the previously computed ScoreResult verbatim. The
    # presentation-only InputMeta is re-stamped per call so two callers
    # who differ only in include_absolute_path don't collide.
    store = CacheStore(root=config.cache_dir) if config.use_cache else None
    pred_key = (
        _prediction_key
        if _prediction_key is not None
        else prediction_cache_key(
            prediction_inputs_from_bundle(bundle, runner_name=_runner_class_path(bundle.source))
        )
    )
    score_key_inputs = score_inputs(
        prediction_key=pred_key,
        cortex_score_version=_CORTEX_SCORE_VERSION,
        schema_version=SCHEMA_VERSION,
        atlas_sha256=schaefer.sha256,
        yeo_atlas_sha256=yeo.sha256,
        network_groups_sha256=network_groups_sha,
        metrics_version=METRICS_VERSION,
        serialization_version=SERIALIZATION_VERSION,
        score_config={
            "scope": config.normalization_scope,
            "epsilon": config.epsilon,
            "reference_id": config.reference_id,
            "include_schaefer_parcels": config.include_schaefer_parcels,
        },
    )
    score_key = score_cache_key(score_key_inputs)
    if store is not None and not config.refresh:
        cached = store.get_score_json(score_key)
        if cached is not None:
            return _rehydrate_cached_score(cached, input_meta)

    preds = coerce_float32(bundle.vertex_predictions)

    # The default output is the 5-network rollup, computed from Yeo-17.
    # Schaefer-400 is still loaded and its SHA recorded in the result's
    # provenance (atlas.atlas_sha256) so the bundled atlas set is fully
    # fingerprinted; opt-in per-parcel Schaefer-400 metrics layer on top
    # without changing this default path.
    yeo_preds = aggregate_to_rois(
        preds,
        yeo.vertex_to_parcel,
        yeo.n_parcels,
    )

    z_yeo = zscore_within_atlas(yeo_preds, eps=config.epsilon)

    summaries = build_network_summary(z_yeo)

    networks = tuple(
        NetworkScore(
            id=s["id"],
            label=s["label"],
            description=s["description"],
            color=s["color"],
            yeo_indices=tuple(s["yeo_indices"]),
            yeo_labels=tuple(s["yeo_labels"]),
            mean_energy=s["mean_energy"],
            peak_energy=s["peak_energy"],
            energy_timeseries=tuple(s["energy_timeseries"]),
            mean_z_timeseries=tuple(s["mean_z_timeseries"]),
            group_definition_sha256=network_groups_sha,
        )
        for s in summaries
    )

    schaefer_detail = (
        _build_schaefer_detail(preds, schaefer, yeo, config.epsilon, manifest.atlas_version)
        if config.include_schaefer_parcels
        else None
    )

    timing = TimingMeta(
        tr_seconds=bundle.tr_seconds,
        hrf_lag_seconds=bundle.hrf_lag_seconds,
        n_segments=bundle.n_segments,
    )
    normalization = NormalizationMeta(
        scope=config.normalization_scope,
        epsilon=config.epsilon,
        reference_id=config.reference_id,
    )
    atlas = AtlasMeta(
        mesh=bundle.mesh,
        n_vertices=bundle.n_vertices,
        atlas_version=manifest.atlas_version,
        atlas_sha256=schaefer.sha256,
        yeo_atlas_sha256=yeo.sha256,
        network_groups_sha256=network_groups_sha,
        network_group_source=manifest.network_group_source,
    )

    torch_version, cuda_available, device = _detect_torch_environment()
    provenance = build_provenance(
        model_id=bundle.model_id,
        model_revision=bundle.model_revision,
        runner=_runner_class_path(bundle.source),
        torch_version=torch_version,
        cuda_available=cuda_available,
        device=device,
    )

    license_restrictions = default_tribev2_license_restrictions()

    # Build the result with an empty result_id, then stamp the audit hash
    # computed from the result's OWN canonical serialization. This makes
    # result_id cover exactly the fields ScoreResult serializes (framing,
    # schema_version, created_at, ...) and removes the drift risk of
    # hand-rebuilding a parallel payload dict. See compute_result_id().
    draft = ScoreResult(
        result_id="",
        created_at=utc_now(),
        input=input_meta,
        timing=timing,
        normalization=normalization,
        atlas=atlas,
        provenance=provenance,
        license_restrictions=license_restrictions,
        warnings=config.warnings,
        networks=networks,
        schaefer=schaefer_detail,
    )
    final = draft.model_copy(update={"result_id": compute_result_id(draft)})

    if store is not None:
        store.put_score_json(score_key, final.to_json(), inputs=score_key_inputs.to_dict())
    return final


def _rehydrate_cached_score(cached_json: str, input_meta: InputMeta) -> ScoreResult:
    """Return a cached ``ScoreResult``, re-stamping the per-call InputMeta.

    The score cache key intentionally excludes presentation-only fields
    (``input.filename`` / ``absolute_path``): two callers scoring the same
    bytes with different ``include_absolute_path`` settings share one
    cached computation. When the cached InputMeta already matches this
    call, the result is returned byte-identical (proving the hit). When it
    differs, only the InputMeta is swapped and the audit ``result_id`` is
    recomputed so it still verifies from the JSON alone.
    """
    result = ScoreResult.model_validate_json(cached_json)
    if result.input == input_meta:
        return result
    restamped = result.model_copy(update={"input": input_meta})
    return restamped.model_copy(update={"result_id": compute_result_id(restamped)})


def _build_schaefer_detail(
    preds: npt.NDArray[np.float32],
    schaefer: AtlasAssets,
    yeo: AtlasAssets,
    epsilon: float,
    atlas_version: str,
) -> SchaeferDetail:
    """Compute the opt-in per-Schaefer-400-parcel detail.

    Aggregates vertices to the 400 Schaefer parcels (same averaging as the
    Yeo path), z-scores within the clip, runs ``processing.metrics``, and
    tags each parcel with its parent Yeo-17 network via the bundled
    Schaefer-400 -> Yeo-17 mapping.
    """
    schaefer_preds = aggregate_to_rois(preds, schaefer.vertex_to_parcel, schaefer.n_parcels)
    z_schaefer = zscore_within_atlas(schaefer_preds, eps=epsilon)
    parcels = build_schaefer_summary(
        z_schaefer,
        schaefer_labels=schaefer.parcel_labels,
        schaefer_to_yeo=load_schaefer400_to_yeo17(),
        yeo_labels=yeo.parcel_labels,
    )
    return SchaeferDetail(
        atlas_version=atlas_version,
        n_parcels=schaefer.n_parcels,
        parcels=tuple(SchaeferParcelScore(**p) for p in parcels),
    )


def score_from_predictions(
    preds: npt.NDArray[np.floating],
    *,
    mesh: str = "fsaverage5",
    tr_seconds: float = 1.0,
    hrf_lag_seconds: float = 5.0,
    model_id: str = "facebook/tribev2",
    model_revision: str = "unknown",
    source: _PredictionSource = "npy",
    segments: tuple[SegmentMeta, ...] | None = None,
    config: ScoreConfig | None = None,
    input_meta: InputMeta | None = None,
) -> ScoreResult:
    """Friendly entry point for the CPU-only postprocessing tier.

    Forces the caller to acknowledge the scientific assumptions
    (mesh, TR, HRF lag, model identity) even when only a bare NumPy
    tensor is on hand. Construct a ``PredictionBundle`` internally and
    delegate to ``score_from_prediction_bundle``.

    Args:
        preds: shape ``(T, V)``, float-compatible. Cast to float32.
        mesh: cortical mesh the predictions live on (default
            ``"fsaverage5"``).
        tr_seconds: TRIBE's effective TR (seconds per segment row).
        hrf_lag_seconds: TRIBE's HRF lag in seconds.
        model_id: HuggingFace-style model id. Default is the TRIBE v2
            id; override if the predictions came from a different model.
        model_revision: model revision / commit / version tag.
            ``"unknown"`` is allowed but discouraged.
        source: one of ``"tribev2"``, ``"npy"``, ``"remote"``, ``"unknown"``.
        segments: optional TRIBE segment time bounds.
        config: optional ``ScoreConfig``.
        input_meta: optional ``InputMeta``.

    Returns:
        A ``ScoreResult``.
    """
    if mesh != "fsaverage5":
        raise UnsupportedMeshError(mesh=mesh, supported=("fsaverage5",))

    # Validate at the public boundary so callers see a clear error
    # before reaching PredictionBundle.__post_init__.
    if not model_id:
        raise ValueError("score_from_predictions(): model_id must be a non-empty string")
    if not model_revision:
        raise ValueError(
            "score_from_predictions(): model_revision must be a non-empty string; "
            "use 'unknown' only if you truly don't know."
        )

    preds_f32 = coerce_float32(preds)
    # Shape-check before reading shape[1] so a 1-D/0-D array fails with a
    # clear ValueError at this boundary instead of an opaque IndexError
    # inside PredictionBundle construction.
    if preds_f32.ndim != 2:
        msg = (
            f"score_from_predictions(): preds must be 2D (T, V); got shape "
            f"{preds_f32.shape}. If you have a 1D time-mean array, reshape to (1, V)."
        )
        raise ValueError(msg)

    bundle = PredictionBundle(
        vertex_predictions=preds_f32,
        mesh="fsaverage5",
        n_vertices=int(preds_f32.shape[1]),
        tr_seconds=tr_seconds,
        hrf_lag_seconds=hrf_lag_seconds,
        model_id=model_id,
        model_revision=model_revision,
        source=source,
        segments=segments or (),
    )
    return score_from_prediction_bundle(bundle, config=config, input_meta=input_meta)


def score(
    video_path: str | Path,
    *,
    runner: PredictionRunner | None = None,
    config: ScoreConfig | None = None,
) -> ScoreResult:
    """Full pipeline: video file -> ScoreResult.

    Requires a ``PredictionRunner``. If none is supplied, the default
    TRIBE v2 runner is loaded lazily; this will raise
    ``MissingOptionalDependencyError`` if the ``[gpu-deps]`` extra and
    TRIBE v2 itself have not been installed.

    Args:
        video_path: path to an .mp4 (or any container ffmpeg understands).
        runner: optional ``PredictionRunner`` instance. Construct one
            explicitly to control device, cache dir, or model revision.
        config: optional ``ScoreConfig``.

    Returns:
        A ``ScoreResult``.

    Raises:
        FileNotFoundError: if ``video_path`` does not exist.
        MissingOptionalDependencyError: if no runner is supplied and
            TRIBE v2 cannot be imported.
    """
    path = Path(video_path)
    if not path.exists():
        msg = f"video file not found: {path}"
        raise FileNotFoundError(msg)

    if runner is None:
        runner = _load_default_runner()
    _validate_runner(runner)
    cfg = config or ScoreConfig()

    # ---- prediction-cache lookup -------------------------------------
    # The expensive part (TRIBE forward pass) is keyed on the video bytes
    # + runner identity, so a second score() on the same clip reuses the
    # predictions even across a cortex-score upgrade (the score cache,
    # which DOES pin the library version, recomputes cheaply on top).
    store = CacheStore(root=cfg.cache_dir) if cfg.use_cache else None
    pred_inputs = prediction_inputs_from_runner(runner, input_content_sha256=_sha256_file(path))
    pred_key = prediction_cache_key(pred_inputs)

    bundle: PredictionBundle | None = None
    if store is not None and not cfg.refresh:
        cached_pred = store.get_prediction_bytes(pred_key)
        if cached_pred is not None:
            npz_bytes, meta = cached_pred
            bundle = bundle_from_cache(npz_bytes, meta)
    if bundle is None:
        bundle = runner.predict_video(path)
        if store is not None:
            store.put_prediction_bytes(
                pred_key,
                bundle_to_npz_bytes(bundle),
                bundle_meta(bundle),
                inputs=pred_inputs.to_dict(),
            )

    input_meta = _build_input_meta(path, include_absolute_path=cfg.include_absolute_path)
    return score_from_prediction_bundle(
        bundle, config=cfg, input_meta=input_meta, _prediction_key=pred_key
    )


# ---------------------------------------------------------------------
# CortexScorer (class form for batch reuse)
# ---------------------------------------------------------------------


class CortexScorer:
    """Load a runner once, score many clips.

    The bare ``score()`` function lazy-loads a default TRIBE v2 runner
    on every call, which is correct for one-shot use but wasteful when
    scoring a batch (TRIBE weights are 12 GB and take ~30 s of cold
    start). Construct a ``CortexScorer`` once and reuse it::

        scorer = CortexScorer()
        for clip in clips:
            scorer.score(clip).save(out_dir / f"{clip.stem}.json")
    """

    def __init__(
        self,
        runner: PredictionRunner | None = None,
        *,
        config: ScoreConfig | None = None,
    ) -> None:
        self._runner = runner
        self._config = config or ScoreConfig()

    @property
    def runner(self) -> PredictionRunner:
        """Return the resident runner, constructing the default lazily."""
        if self._runner is None:
            self._runner = _load_default_runner()
        return self._runner

    def score(self, video_path: str | Path) -> ScoreResult:
        return score(video_path, runner=self.runner, config=self._config)


# ---------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------


def _load_default_runner() -> PredictionRunner:
    """Lazy import of the TRIBE v2 runner.

    Kept here (not at module top) so ``import cortex_score`` never pays
    the torch import cost. Importing ``runners.tribev2`` itself is cheap
    and torch-free — it only depends on numpy + cortex_score internals;
    torch and tribev2 are imported lazily inside ``TribeV2Runner._load()``.
    So the missing-optional-dependency error correctly surfaces from
    ``predict_video()`` (covered by
    ``test_score_without_runner_raises_missing_optional_dep``), not here.
    """
    from cortex_score.runners.tribev2 import TribeV2Runner

    return TribeV2Runner()


def _runner_class_path(source: str) -> str:
    """Map PredictionBundle.source to a runner class path string."""
    if source == "tribev2":
        return "cortex_score.runners.tribev2.TribeV2Runner"
    return "external"


def _validate_runner(runner: PredictionRunner) -> None:
    """Fail fast if a custom runner doesn't carry the provenance attributes.

    The ``PredictionRunner`` Protocol declares ``model_id`` and
    ``model_revision`` as required attributes, but Python's
    ``@runtime_checkable`` only verifies *methods*, not data attributes.
    A custom runner missing one of these would silently pass an
    ``isinstance(runner, PredictionRunner)`` check and then write an
    empty string into ``ScoreResult.provenance.model_id`` /
    ``model_revision``, corrupting the audit trail.

    This guard is called once per ``score()`` invocation right before
    ``runner.predict_video()`` so the error surfaces close to the
    caller's point of confusion (not three frames deep inside
    aggregation).
    """
    model_id = getattr(runner, "model_id", None)
    model_revision = getattr(runner, "model_revision", None)
    cls_name = type(runner).__name__
    if not isinstance(model_id, str) or not model_id:
        msg = (
            f"Runner {cls_name} must define a non-empty 'model_id' attribute "
            "(declared by the PredictionRunner Protocol). Provenance fields "
            "in ScoreResult depend on it."
        )
        raise ValueError(msg)
    if not isinstance(model_revision, str) or not model_revision:
        msg = (
            f"Runner {cls_name} must define a non-empty 'model_revision' "
            "attribute (declared by the PredictionRunner Protocol). Use "
            "'unknown' if a revision truly cannot be determined; never leave it empty."
        )
        raise ValueError(msg)


def _build_input_meta(path: Path, *, include_absolute_path: bool = False) -> InputMeta:
    """Build an ``InputMeta`` for a real file on disk.

    Computes SHA-256 chunked so a 100 MB clip doesn't blow memory.
    Other fields (duration, fps, resolution) are filled in when we
    have ffprobe access — left None here to keep this helper
    side-effect-free.

    Args:
        path: source video file path.
        include_absolute_path: when True, embed the resolved absolute
            path in ``InputMeta.absolute_path``. Default False to avoid
            leaking the user's filesystem layout into shareable JSON.
    """
    sha = _sha256_file(path)
    return InputMeta(
        filename=path.name,
        absolute_path=str(path.resolve()) if include_absolute_path else None,
        content_sha256=sha,
    )


def _sha256_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# Re-exports for cortex_score.__init__.py convenience.
__all__ = [
    "CortexScorer",
    "ScoreConfig",
    "score",
    "score_from_prediction_bundle",
    "score_from_predictions",
]
