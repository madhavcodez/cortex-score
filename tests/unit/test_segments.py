"""Branch coverage for the TRIBE segment parser seam.

Pulled out of the GPU-only runner so it is testable without torch/TRIBE.
The DataFrame branch is duck-typed (``.columns`` + ``.iterrows``), so a
tiny stub exercises it with no pandas dependency.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from cortex_score.exceptions import PreprocessingWarning
from cortex_score.runners.segments import parse_segments


class _FakeDataFrame:
    """Minimal pandas-DataFrame-like: ``.columns`` + ``.iterrows()``."""

    def __init__(self, rows: list[dict[str, float]], columns: list[str]) -> None:
        self._rows = rows
        self.columns = columns

    def iterrows(self) -> Iterator[tuple[int, dict[str, float]]]:
        yield from enumerate(self._rows)


def test_none_returns_empty() -> None:
    assert parse_segments(None) == ()


def test_non_iterable_returns_empty() -> None:
    assert parse_segments(object()) == ()


def test_dataframe_like_start_end() -> None:
    df = _FakeDataFrame(
        [{"start": 0.0, "end": 1.0}, {"start": 1.0, "end": 2.5}],
        columns=["start", "end"],
    )
    segs = parse_segments(df)
    assert len(segs) == 2
    assert (segs[0].index, segs[0].start_s, segs[0].end_s) == (0, 0.0, 1.0)
    assert (segs[1].index, segs[1].start_s, segs[1].end_s) == (1, 1.0, 2.5)


def test_dataframe_like_alternate_column_names() -> None:
    df = _FakeDataFrame([{"t_start": 3.0, "t_end": 4.0}], columns=["t_start", "t_end"])
    segs = parse_segments(df)
    assert (segs[0].start_s, segs[0].end_s) == (3.0, 4.0)


def test_dataframe_like_unrecognized_columns_warns_and_returns_empty() -> None:
    df = _FakeDataFrame([{"foo": 1.0}], columns=["foo", "bar"])
    with pytest.warns(PreprocessingWarning, match="unrecognized columns"):
        assert parse_segments(df) == ()


def test_iterable_of_dicts() -> None:
    segs = parse_segments([{"start": 0.0, "end": 1.0}, {"start_s": 2.0, "end_s": 3.0}])
    assert len(segs) == 2
    assert (segs[0].start_s, segs[0].end_s) == (0.0, 1.0)
    assert (segs[1].start_s, segs[1].end_s) == (2.0, 3.0)


def test_iterable_zero_start_is_preserved() -> None:
    """A legitimate 0.0-second start must not be dropped by or-chaining."""
    segs = parse_segments([{"start": 0.0, "end": 5.0}])
    assert segs[0].start_s == 0.0


def test_iterable_missing_keys_default_to_zero() -> None:
    segs = parse_segments([{"unrelated": 1.0}])
    assert (segs[0].start_s, segs[0].end_s) == (0.0, 0.0)


def test_iterable_non_dict_items_are_skipped() -> None:
    segs = parse_segments([{"start": 1.0, "end": 2.0}, "not-a-dict", 42])
    assert len(segs) == 1


def test_iterable_typeerror_mid_parse_warns_and_keeps_parsed() -> None:
    class _Boom:
        def __iter__(self) -> Iterator[object]:
            yield {"start": 0.0, "end": 1.0}
            raise TypeError("simulated upstream change")

    with pytest.warns(PreprocessingWarning, match="during parsing"):
        segs = parse_segments(_Boom())
    assert len(segs) == 1  # the one good segment survives
