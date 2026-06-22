"""The two-tier cache wired into the scoring path.

``tests/integration/test_cache.py`` proves the *key derivation* and the
*store primitives*. This file proves the cache is actually *connected* to
``score_from_predictions`` / ``score`` — a second identical call is served
from cache, mutating any scoring input forces a recompute, and the
``--no-cache`` / ``--refresh`` toggles behave.

How a hit is proven: ``cortex_score.api.utc_now`` is monkeypatched to a
monotonic fake clock. A recompute stamps a *fresh* ``created_at``; a cache
hit returns the *original* ``created_at``. So ``created_at`` equality
distinguishes a real hit from a (coincidentally identical) recompute.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from itertools import count

import numpy as np
import pytest

from cortex_score import score_from_prediction_bundle, score_from_predictions
from cortex_score.api import ScoreConfig
from cortex_score.cache import CacheStore
from cortex_score.schemas import InputMeta, PredictionBundle


def _preds(seed: int = 0, t: int = 5) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((t, 20484)).astype(np.float32)


@pytest.fixture
def _fake_clock(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Monotonic ``utc_now`` so created_at distinguishes hit from recompute."""
    base = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
    counter = count()
    monkeypatch.setattr(
        "cortex_score.api.utc_now",
        lambda: base + dt.timedelta(seconds=next(counter)),
    )
    yield


def test_second_identical_call_is_served_from_cache(_fake_clock: None) -> None:
    preds = _preds(seed=1)
    r1 = score_from_predictions(preds, model_revision="cache-test")
    r2 = score_from_predictions(preds, model_revision="cache-test")

    # A recompute would have advanced the fake clock; a hit returns the
    # original timestamp verbatim.
    assert r2.created_at == r1.created_at
    assert r2.result_id == r1.result_id
    assert r1.to_json() == r2.to_json()

    # Exactly one score-cache entry was written.
    assert CacheStore().info()["scores_count"] == 1


@pytest.mark.parametrize(
    ("kwargs_a", "kwargs_b"),
    [
        # different predictions -> different prediction key -> miss
        ({"seed": 1}, {"seed": 2}),
    ],
)
def test_different_predictions_force_a_miss(
    _fake_clock: None,
    kwargs_a: dict[str, int],
    kwargs_b: dict[str, int],
) -> None:
    r1 = score_from_predictions(_preds(**kwargs_a), model_revision="m")
    r2 = score_from_predictions(_preds(**kwargs_b), model_revision="m")
    assert r2.created_at != r1.created_at  # recomputed
    assert CacheStore().info()["scores_count"] == 2


def test_config_change_forces_a_miss(_fake_clock: None) -> None:
    preds = _preds(seed=3)
    r1 = score_from_predictions(preds, model_revision="m", config=ScoreConfig(epsilon=1e-6))
    r2 = score_from_predictions(preds, model_revision="m", config=ScoreConfig(epsilon=1e-3))
    # Same predictions, but epsilon is a scoring-config input -> miss.
    assert r2.created_at != r1.created_at
    assert CacheStore().info()["scores_count"] == 2


def test_model_revision_change_forces_a_miss(_fake_clock: None) -> None:
    preds = _preds(seed=4)
    r1 = score_from_predictions(preds, model_revision="rev-a")
    r2 = score_from_predictions(preds, model_revision="rev-b")
    assert r2.created_at != r1.created_at
    assert CacheStore().info()["scores_count"] == 2


def test_no_cache_writes_nothing(_fake_clock: None) -> None:
    preds = _preds(seed=5)
    cfg = ScoreConfig(use_cache=False)
    r1 = score_from_predictions(preds, model_revision="m", config=cfg)
    r2 = score_from_predictions(preds, model_revision="m", config=cfg)
    # No cache -> every call recomputes, nothing is written.
    assert r2.created_at != r1.created_at
    assert CacheStore().info()["scores_count"] == 0


def test_refresh_recomputes_and_overwrites(_fake_clock: None) -> None:
    preds = _preds(seed=6)
    r1 = score_from_predictions(preds, model_revision="m")  # warm
    r2 = score_from_predictions(preds, model_revision="m")  # hit
    assert r2.created_at == r1.created_at
    r3 = score_from_predictions(
        preds, model_revision="m", config=ScoreConfig(refresh=True)
    )  # forced recompute
    assert r3.created_at != r1.created_at
    # Still a single key (refresh overwrites in place).
    assert CacheStore().info()["scores_count"] == 1


def test_cache_hit_restamps_per_call_input_meta(_fake_clock: None) -> None:
    """A hit must reflect THIS call's InputMeta, not the cached one.

    ``include_absolute_path`` / filename are presentation-only and
    deliberately excluded from the score-cache key, so two callers who
    differ only there share one cached computation but must each get their
    own InputMeta back (with a correctly recomputed, still-verifiable
    result_id).
    """
    bundle = PredictionBundle(
        vertex_predictions=_preds(seed=7),
        mesh="fsaverage5",
        n_vertices=20484,
        tr_seconds=1.0,
        hrf_lag_seconds=5.0,
        model_id="facebook/tribev2",
        model_revision="m",
    )
    meta_a = InputMeta(filename="a.mp4", content_sha256="a" * 64)
    meta_b = InputMeta(filename="b.mp4", content_sha256="b" * 64)

    r1 = score_from_prediction_bundle(bundle, input_meta=meta_a)  # miss, stores
    r2 = score_from_prediction_bundle(bundle, input_meta=meta_b)  # hit, re-stamped

    assert r2.created_at == r1.created_at  # served from cache (no recompute)
    assert r1.input.filename == "a.mp4"
    assert r2.input.filename == "b.mp4"
    assert r2.result_id != r1.result_id  # different presentation -> different id

    # The recomputed id must still verify from the serialized JSON alone.
    from cortex_score.schemas import ScoreResult, compute_result_id

    rebuilt = ScoreResult.model_validate_json(r2.to_json())
    blanked = rebuilt.model_copy(update={"result_id": ""})
    assert compute_result_id(blanked) == r2.result_id
    # Network scores are identical (same predictions); only presentation differs.
    assert [n.mean_energy for n in r1.networks] == [n.mean_energy for n in r2.networks]


def test_cache_manifest_records_score_inputs(_fake_clock: None) -> None:
    score_from_predictions(_preds(seed=8), model_revision="m")
    store = CacheStore()
    manifest = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    assert len(manifest["scores"]) == 1
    (entry,) = manifest["scores"].values()
    # The 9-input score key is recorded for "why did this hit/miss?" debugging.
    assert set(entry["inputs"]) == {
        "prediction_key",
        "cortex_score_version",
        "schema_version",
        "atlas_sha256",
        "yeo_atlas_sha256",
        "network_groups_sha256",
        "normalization_config_sha256",
        "metrics_version",
        "serialization_version",
    }
