"""cortex-score

Score any video for predicted cortical engagement across 5 brain networks
(visual, language, faces, attention, motion). Built on Meta FAIR's TRIBE v2.

What this actually does: summarizes TRIBE v2 predicted cortical responses
for any video across five Cortexia-defined network groups.

What this does NOT do: measure real viewer engagement. The numbers are
predictions for an average subject on the fsaverage5 cortical mesh,
not measurements from a real viewer.

Public API:

    from cortex_score import (
        score,                          # full pipeline (requires [gpu-deps] + TRIBE)
        score_from_predictions,         # CPU-only: friendly form, requires explicit metadata
        score_from_prediction_bundle,   # CPU-only: type-safe form
        PredictionBundle,
        ScoreResult,
        NetworkScore,
        CortexScoreError,
    )

The full ``score()`` path lazily imports torch and TRIBE v2 inside the
runner; importing this module by itself is fast and does not require a
GPU. See README for the install matrix.
"""

from __future__ import annotations

# High-level API. score_from_predictions / score_from_prediction_bundle
# stay CPU-only; score() lazily resolves a runner.
from cortex_score.api import (
    CortexScorer,
    ScoreConfig,
    score,
    score_from_prediction_bundle,
    score_from_predictions,
)
from cortex_score.exceptions import (
    AtlasMismatchError,
    CortexScoreError,
    IncompatiblePredictionShapeError,
    MissingExternalToolError,
    MissingOptionalDependencyError,
    ModelLicenseError,
    PreprocessingWarning,
    UnsupportedMeshError,
)

# Schemas and processing modules are pure NumPy / Pydantic — safe to
# import eagerly.
from cortex_score.schemas import (
    AtlasMeta,
    InputMeta,
    NetworkScore,
    NormalizationMeta,
    PredictionBundle,
    ProvenanceMeta,
    SchaeferDetail,
    SchaeferParcelScore,
    ScoreResult,
    SegmentMeta,
    TimingMeta,
)
from cortex_score.version import __version__

# Semantic grouping (Version > API > Schemas > Exceptions) is more
# readable in docs than alphabetical, so the RUF022 sort hint is
# silenced. Keep the groups stable; changes here ripple into __init__'s
# public surface.
__all__ = [  # noqa: RUF022
    # Version
    "__version__",
    # Top-level API
    "score",
    "score_from_predictions",
    "score_from_prediction_bundle",
    "CortexScorer",
    "ScoreConfig",
    # Schemas
    "PredictionBundle",
    "ScoreResult",
    "NetworkScore",
    "InputMeta",
    "TimingMeta",
    "AtlasMeta",
    "NormalizationMeta",
    "ProvenanceMeta",
    "SegmentMeta",
    "SchaeferDetail",
    "SchaeferParcelScore",
    # Exceptions
    "CortexScoreError",
    "MissingOptionalDependencyError",
    "MissingExternalToolError",
    "IncompatiblePredictionShapeError",
    "UnsupportedMeshError",
    "AtlasMismatchError",
    "ModelLicenseError",
    "PreprocessingWarning",
]
