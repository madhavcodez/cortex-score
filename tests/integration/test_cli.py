"""CLI smoke tests via typer's test runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from cortex_score.cli import app

runner = CliRunner()


def test_python_m_cortex_score_runs() -> None:
    """`python -m cortex_score schema` must work via the __main__ shim."""
    proc = subprocess.run(
        [sys.executable, "-m", "cortex_score", "schema"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert "properties" in parsed or "$defs" in parsed


def test_help_shows_framing() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Score any video for predicted cortical engagement" in result.output
    assert "does not measure real viewer engagement" in result.output


def test_schema_emits_valid_json() -> None:
    result = runner.invoke(app, ["schema"])
    assert result.exit_code == 0
    parsed = json.loads(result.output)
    assert "$defs" in parsed or "properties" in parsed


def test_cache_info_returns_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CORTEX_SCORE_CACHE_DIR", str(tmp_path))
    result = runner.invoke(app, ["cache", "info"])
    assert result.exit_code == 0
    info = json.loads(result.output)
    assert info["root"].endswith(tmp_path.name)
    assert info["scores_count"] == 0


def test_cache_clear_succeeds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CORTEX_SCORE_CACHE_DIR", str(tmp_path))
    result = runner.invoke(app, ["cache", "clear"])
    assert result.exit_code == 0


def test_doctor_runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """doctor should never raise; it reports environment state."""
    monkeypatch.setenv("CORTEX_SCORE_CACHE_DIR", str(tmp_path))
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "python" in result.output
    assert "cortex-score" in result.output


def test_from_predictions_writes_json(tmp_path: Path) -> None:
    preds_path = tmp_path / "p.npy"
    out_path = tmp_path / "result.json"
    np.save(preds_path, np.random.default_rng(0).standard_normal((4, 20484)).astype(np.float32))

    result = runner.invoke(
        app,
        [
            "from-predictions",
            str(preds_path),
            "-o",
            str(out_path),
            "--model-revision",
            "cli-test",
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_path.exists()
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["provenance"]["model_revision"] == "cli-test"
    assert len(parsed["networks"]) == 5


def test_from_predictions_stdout_when_no_output(tmp_path: Path) -> None:
    preds_path = tmp_path / "p.npy"
    np.save(preds_path, np.random.default_rng(1).standard_normal((3, 20484)).astype(np.float32))

    result = runner.invoke(app, ["from-predictions", str(preds_path), "--compact"])
    assert result.exit_code == 0
    parsed = json.loads(result.output)
    assert "schema_version" in parsed


def test_cache_info_nonzero_after_scoring_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`cache info` must report a real, non-zero score count after scoring."""
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("CORTEX_SCORE_CACHE_DIR", str(cache_dir))
    preds_path = tmp_path / "p.npy"
    np.save(preds_path, np.random.default_rng(3).standard_normal((4, 20484)).astype(np.float32))

    run = runner.invoke(app, ["from-predictions", str(preds_path), "--model-revision", "cli"])
    assert run.exit_code == 0, run.output

    info = runner.invoke(app, ["cache", "info"])
    assert info.exit_code == 0
    assert json.loads(info.output)["scores_count"] == 1


def test_from_predictions_no_cache_flag_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("CORTEX_SCORE_CACHE_DIR", str(cache_dir))
    preds_path = tmp_path / "p.npy"
    np.save(preds_path, np.random.default_rng(4).standard_normal((4, 20484)).astype(np.float32))

    run = runner.invoke(
        app, ["from-predictions", str(preds_path), "--model-revision", "cli", "--no-cache"]
    )
    assert run.exit_code == 0, run.output

    info = runner.invoke(app, ["cache", "info"])
    assert json.loads(info.output)["scores_count"] == 0


def test_score_requires_output_dir_for_multiple_inputs(tmp_path: Path) -> None:
    v1 = tmp_path / "a.mp4"
    v2 = tmp_path / "b.mp4"
    v1.touch()
    v2.touch()
    result = runner.invoke(app, ["score", str(v1), str(v2)])
    assert result.exit_code == 2
    assert "--output-dir" in result.output or "output-dir" in (result.stderr or "")


def test_score_missing_file_exits_cleanly(tmp_path: Path) -> None:
    """A missing video must exit 1 with a clean message, not a traceback."""
    result = runner.invoke(app, ["score", str(tmp_path / "nope.mp4")])
    assert result.exit_code == 1
    assert "not found" in result.output
    # No leaked Python traceback.
    assert "Traceback" not in result.output


def test_from_predictions_unsupported_mesh_exits_cleanly(tmp_path: Path) -> None:
    preds_path = tmp_path / "p.npy"
    np.save(preds_path, np.random.default_rng(2).standard_normal((3, 20484)).astype(np.float32))
    result = runner.invoke(app, ["from-predictions", str(preds_path), "--mesh", "fsaverage6"])
    assert result.exit_code == 1
    assert "not supported" in result.output
    assert "Traceback" not in result.output


def test_from_predictions_non_2d_npy_exits_cleanly(tmp_path: Path) -> None:
    preds_path = tmp_path / "bad.npy"
    np.save(preds_path, np.zeros(20484, dtype=np.float32))  # 1-D
    result = runner.invoke(app, ["from-predictions", str(preds_path)])
    assert result.exit_code == 1
    assert "2D" in result.output
    assert "Traceback" not in result.output
