"""Coerce a TRIBE v2 ``segments`` object into ``tuple[SegmentMeta, ...]``.

Pulled out of the GPU-only ``runners.tribev2`` module so it is importable
and testable without torch / TRIBE / pandas installed (the TRIBE runner is
``@pytest.mark.gpu`` and omitted from coverage; this seam is not).

TRIBE returns a pandas-DataFrame-like in current ``main``, but we never
``import pandas`` here: we **duck-type** it (``.columns`` + ``.iterrows``)
so the parser also works with any DataFrame-like, survives a pandas
version bump, and can be unit-tested with a tiny stub. Anything else
iterable is treated as an iterable of per-segment dicts.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable
from typing import Any, cast

from cortex_score.exceptions import PreprocessingWarning
from cortex_score.schemas import SegmentMeta

_START_KEYS = ("start", "start_s", "t_start")
_END_KEYS = ("end", "end_s", "t_end")


def parse_segments(segments_obj: object) -> tuple[SegmentMeta, ...]:
    """Coerce ``segments_obj`` into ``tuple[SegmentMeta, ...]``.

    Accepts (in priority order):

    1. A DataFrame-like (anything exposing ``.columns`` and a callable
       ``.iterrows``) — e.g. a pandas DataFrame.
    2. An iterable of per-segment mappings with ``start``/``end`` keys
       (or ``start_s``/``end_s`` / ``t_start``/``t_end``).

    Returns an empty tuple for ``None`` or an unrecognized/empty shape,
    warning (never raising) when timing cannot be recovered so a missing
    segment layout degrades to "no timing" instead of crashing scoring.
    """
    if segments_obj is None:
        return ()

    columns = getattr(segments_obj, "columns", None)
    iterrows = getattr(segments_obj, "iterrows", None)
    if columns is not None and callable(iterrows):
        return _parse_dataframe_like(segments_obj, columns)

    if not isinstance(segments_obj, Iterable):
        return ()
    return _parse_iterable_of_dicts(cast(Iterable[object], segments_obj))


def _parse_dataframe_like(df: Any, columns: Any) -> tuple[SegmentMeta, ...]:
    col_map = {str(c).lower(): c for c in columns}
    start_col = _first_present(col_map, _START_KEYS)
    end_col = _first_present(col_map, _END_KEYS)
    if start_col is None or end_col is None:
        warnings.warn(
            "TRIBE segments table has unrecognized columns "
            f"{list(columns)!r}; segment timing will be absent from the "
            "PredictionBundle.",
            PreprocessingWarning,
            stacklevel=2,
        )
        return ()

    out: list[SegmentMeta] = []
    for i, (_, row) in enumerate(df.iterrows()):
        out.append(SegmentMeta(index=i, start_s=float(row[start_col]), end_s=float(row[end_col])))
    return tuple(out)


def _parse_iterable_of_dicts(iterable: Iterable[object]) -> tuple[SegmentMeta, ...]:
    out: list[SegmentMeta] = []
    try:
        for i, item in enumerate(iterable):
            if isinstance(item, dict):
                d = cast(dict[str, object], item)
                start = _pick(d, _START_KEYS)
                end = _pick(d, _END_KEYS)
                out.append(SegmentMeta(index=i, start_s=start, end_s=end))
        return tuple(out)
    except TypeError as exc:
        # Unexpected element type from a future TRIBE change: keep whatever
        # parsed cleanly and surface the rest rather than silently dropping
        # all segments with no diagnostic.
        warnings.warn(
            f"TRIBE segments object raised {exc!r} during parsing; "
            f"returning {len(out)} segment(s) parsed before the error.",
            PreprocessingWarning,
            stacklevel=2,
        )
        return tuple(out)


def _first_present(col_map: dict[str, Any], keys: tuple[str, ...]) -> Any | None:
    for key in keys:
        if key in col_map:
            return col_map[key]
    return None


def _pick(d: dict[str, object], keys: tuple[str, ...], *, default: float = 0.0) -> float:
    """Return the first present key's value as a float.

    Uses ``in`` rather than truthiness because a legitimate ``0.0`` second
    (start of clip) would otherwise be skipped by ``or``-chaining — the
    bug surfaced in pre-v0.1 review.
    """
    for key in keys:
        if key in d:
            return float(d[key])  # type: ignore[arg-type]
    return default
