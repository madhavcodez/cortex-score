"""End-to-end ``score(video, runner=...)`` coverage on CPU.

The headline ``score()`` orchestration was previously exercised only by
the GPU-only ``modal_smoke.py`` (needs an A100 + Modal + R2) — every unit
test stopped at ``score_from_predictions``. ``ReplayRunner`` lets the full
path run on CPU, so this drives ``score()`` through input hashing, PII-safe
InputMeta, provenance, license restrictions, and BOTH cache tiers.
"""

from __future__ import annotations

import datetime as dt
from itertools import count
from pathlib import Path

import numpy as np
import pytest

from cortex_score import score
from cortex_score.api import ScoreConfig
from cortex_score.cache import CacheStore
from cortex_score.runners import ReplayRunner
from cortex_score.schemas import PredictionBundle, ScoreResult, SegmentMeta, compute_result_id

_FULL_SHA = "34f52344e5ba96660fac877393e1954e399d3ef3"


def _write_preds(path: Path, *, t: int = 6, seed: int = 11) -> Path:
    arr = np.random.default_rng(seed).standard_normal((t, 20484)).astype(np.float32)
    np.save(path, arr)
    return path


def _video(tmp_path: Path, name: str = "clip.mp4", data: bytes = b"fake-mp4-bytes") -> Path:
    p = tmp_path / name
    p.write_bytes(data)
    return p


class _CountingReplayRunner(ReplayRunner):
    """ReplayRunner that records how many times predict_video ran."""

    calls = 0

    def predict_video(self, path: Path) -> PredictionBundle:
        self.calls += 1
        return super().predict_video(path)


def test_score_full_path_with_replay_runner(tmp_path: Path) -> None:
    preds = _write_preds(tmp_path / "preds.npy")
    video = _video(tmp_path)
    runner = ReplayRunner(preds, model_revision=_FULL_SHA, segments=(SegmentMeta(0, 0.0, 1.0),))

    result = score(video, runner=runner)

    # Networks
    assert [n.id for n in result.networks] == [
        "visual",
        "language",
        "faces",
        "attention",
        "motion",
    ]
    # Provenance reflects the runner, not a default.
    assert result.provenance.model_revision == _FULL_SHA
    assert result.provenance.runner == "external"  # source="npy" -> external
    assert result.provenance.cortex_score_version
    # PII-safe InputMeta by default.
    assert result.input.filename == "clip.mp4"
    assert result.input.absolute_path is None
    assert result.input.content_sha256 is not None and len(result.input.content_sha256) == 64
    # License restriction recorded in-band.
    tribe = next(r for r in result.license_restrictions if r.component == "TRIBE v2")
    assert "CC-BY-NC" in tribe.license
    # Timing carries the replayed segment count.
    assert result.timing.n_segments == 6
    # result_id verifies from the serialized JSON alone.
    rebuilt = ScoreResult.model_validate_json(result.to_json())
    assert compute_result_id(rebuilt.model_copy(update={"result_id": ""})) == result.result_id


def test_score_opt_in_absolute_path(tmp_path: Path) -> None:
    preds = _write_preds(tmp_path / "preds.npy")
    video = _video(tmp_path)
    runner = ReplayRunner(preds, model_revision=_FULL_SHA)
    result = score(video, runner=runner, config=ScoreConfig(include_absolute_path=True))
    assert result.input.absolute_path == str(video.resolve())


def test_score_reuses_prediction_cache_on_second_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second score() on the same video must NOT re-run the runner."""
    base = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    ticks = count()

    def _clock() -> dt.datetime:
        return base + dt.timedelta(seconds=next(ticks))

    monkeypatch.setattr("cortex_score.api.utc_now", _clock)

    preds = _write_preds(tmp_path / "preds.npy")
    video = _video(tmp_path)
    runner = _CountingReplayRunner(preds, model_revision=_FULL_SHA)

    r1 = score(video, runner=runner)
    r2 = score(video, runner=runner)

    # predict_video ran exactly once (2nd call hit the prediction cache).
    assert runner.calls == 1
    # Score cache hit too: byte-identical, original created_at preserved.
    assert r2.created_at == r1.created_at
    assert r2.result_id == r1.result_id

    info = CacheStore().info()
    assert info["predictions_count"] == 1
    assert info["scores_count"] == 1


def test_score_refresh_reruns_runner(tmp_path: Path) -> None:
    preds = _write_preds(tmp_path / "preds.npy")
    video = _video(tmp_path)
    runner = _CountingReplayRunner(preds, model_revision=_FULL_SHA)

    score(video, runner=runner)  # populates both caches
    assert runner.calls == 1
    score(video, runner=runner, config=ScoreConfig(refresh=True))  # forced recompute
    assert runner.calls == 2


def test_score_no_cache_does_not_persist(tmp_path: Path) -> None:
    preds = _write_preds(tmp_path / "preds.npy")
    video = _video(tmp_path)
    runner = _CountingReplayRunner(preds, model_revision=_FULL_SHA)
    cfg = ScoreConfig(use_cache=False)

    score(video, runner=runner, config=cfg)
    score(video, runner=runner, config=cfg)

    assert runner.calls == 2  # nothing cached -> runner runs every time
    info = CacheStore().info()
    assert info["predictions_count"] == 0
    assert info["scores_count"] == 0


def test_replay_runner_rejects_1d_predictions(tmp_path: Path) -> None:
    bad = tmp_path / "bad.npy"
    np.save(bad, np.zeros(20484, dtype=np.float32))  # 1-D
    runner = ReplayRunner(bad, model_revision=_FULL_SHA)
    with pytest.raises(ValueError, match="must be 2D"):
        score(_video(tmp_path), runner=runner)


def test_replay_runner_reads_npz_single_array(tmp_path: Path) -> None:
    npz = tmp_path / "preds.npz"
    arr = np.random.default_rng(2).standard_normal((4, 20484)).astype(np.float32)
    np.savez_compressed(npz, vertex_predictions=arr)
    runner = ReplayRunner(npz, model_revision=_FULL_SHA)
    result = score(_video(tmp_path), runner=runner)
    assert result.timing.n_segments == 4


def test_replay_runner_rejects_multi_array_npz(tmp_path: Path) -> None:
    npz = tmp_path / "two.npz"
    np.savez_compressed(
        npz,
        a=np.zeros((2, 20484), dtype=np.float32),
        b=np.zeros((2, 20484), dtype=np.float32),
    )
    runner = ReplayRunner(npz, model_revision=_FULL_SHA)
    with pytest.raises(ValueError, match="single array"):
        score(_video(tmp_path), runner=runner)
