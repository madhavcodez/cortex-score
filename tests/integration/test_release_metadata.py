"""Keep release metadata in sync.

The package version is derived from git tags (hatch-vcs), but CITATION.cff
and CHANGELOG.md are hand-maintained. They drift silently unless something
checks them. These tests assert CITATION's ``version``/``date-released``
match the latest released CHANGELOG entry, so cutting a release means
bumping both in lockstep (the failure message says exactly what to fix).
"""

from __future__ import annotations

import re
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_CITATION = _REPO / "CITATION.cff"
_CHANGELOG = _REPO / "CHANGELOG.md"

# Matches "## [0.2.0] - 2026-06-21" (skips "## [Unreleased]").
_RELEASE_RE = re.compile(r"^## \[(?P<version>\d+\.\d+\.\d+)\]\s*-\s*(?P<date>\d{4}-\d{2}-\d{2})")


def _latest_changelog_release() -> tuple[str, str]:
    for line in _CHANGELOG.read_text(encoding="utf-8").splitlines():
        m = _RELEASE_RE.match(line)
        if m:
            return m.group("version"), m.group("date")
    raise AssertionError("no released version found in CHANGELOG.md")


def _citation_field(name: str) -> str:
    pattern = re.compile(rf'^{re.escape(name)}:\s*"?(?P<value>[^"\n]+)"?\s*$')
    for line in _CITATION.read_text(encoding="utf-8").splitlines():
        m = pattern.match(line)
        if m:
            return m.group("value").strip()
    raise AssertionError(f"{name!r} not found in CITATION.cff")


def test_citation_version_matches_latest_changelog_release() -> None:
    version, _ = _latest_changelog_release()
    assert _citation_field("version") == version, (
        "CITATION.cff version is out of sync with the latest CHANGELOG release; "
        "bump both when cutting a release."
    )


def test_citation_date_matches_latest_changelog_release() -> None:
    _, date = _latest_changelog_release()
    assert _citation_field("date-released") == date, (
        "CITATION.cff date-released is out of sync with the latest CHANGELOG release."
    )
