"""Prediction runners.

A runner produces a ``PredictionBundle`` from a video file. The base
``PredictionRunner`` Protocol makes the architecture pluggable so the
core library can score with TRIBE v2 today and with future encoders
tomorrow without rewriting the public API.
"""

from __future__ import annotations

from cortex_score.runners.base import PredictionRunner
from cortex_score.runners.replay import ReplayRunner

# TribeV2Runner is intentionally NOT re-exported here: importing it is
# torch-free, but keeping it behind cortex_score.runners.tribev2 signals
# that it is the heavy, GPU-only path. ReplayRunner is CPU-only and safe
# to surface alongside the Protocol.
__all__ = ["PredictionRunner", "ReplayRunner"]
