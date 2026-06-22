"""Pytest configuration.

Adds the in-repo ``src/`` to ``sys.path`` so tests run against the
working tree without needing ``pip install -e .`` first. CI does an
editable install anyway, but this makes the local loop friction-free.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


@pytest.fixture(autouse=True)
def _isolated_cache_dir(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Point the cache at a fresh per-test directory.

    Now that the scoring path reads/writes the on-disk cache, an
    unisolated test would (a) pollute the developer's real
    ``~/.cache/cortex-score`` and (b) leak cached scores between tests,
    making cache-hit/miss assertions order-dependent. Setting
    ``CORTEX_SCORE_CACHE_DIR`` per test (which ``default_cache_dir()``
    honors) gives every test a clean, throwaway cache. Tests that set the
    env var themselves simply override this one.
    """
    cache_dir = tmp_path_factory.mktemp("cortex_score_cache")
    monkeypatch.setenv("CORTEX_SCORE_CACHE_DIR", str(cache_dir))
    yield
