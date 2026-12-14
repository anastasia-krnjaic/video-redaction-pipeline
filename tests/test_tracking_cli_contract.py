from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from redactor import cli, tracking


@pytest.mark.parametrize("override", [None, 0.70, 0.0])
def test_track_median_score_uses_selected_default_or_explicit_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    override: float | None,
) -> None:
    input_path = tmp_path / "synthetic-input"
    detections_path = tmp_path / "synthetic-detections.jsonl"
    input_path.touch()
    detections_path.touch()
    captured: dict[str, Any] = {}
    production_default = inspect.signature(tracking.run_tracking).parameters[
        "min_auto_median_score"
    ].default

    def capture_tracking(input_video: Path, **options: Any) -> dict[str, int]:
        assert input_video == input_path
        captured.update(options)
        return {
            "frames_processed": 0,
            "auto_confirmed_tracks": 0,
            "review_candidate_tracks": 0,
            "rejected_tracks": 0,
        }

    monkeypatch.setattr(tracking, "run_tracking", capture_tracking)
    arguments = [
        "track",
        str(input_path),
        "--detections",
        str(detections_path),
        "--output-dir",
        str(tmp_path / "output"),
    ]
    if override is not None:
        arguments.extend(["--min-auto-median-score", str(override)])

    result = CliRunner().invoke(cli.main, arguments)

    assert result.exit_code == 0, result.output
    assert production_default == tracking.DEFAULT_MIN_AUTO_MEDIAN_SCORE == 0.30
    assert captured["min_auto_median_score"] == (
        production_default if override is None else override
    )
