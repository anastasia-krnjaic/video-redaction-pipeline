import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from redactor import case_pipeline, plate_tracking
from redactor.privacy_records import CATEGORY_PLATE
from redactor.scene_evidence import SceneEvidence


def test_adjacent_transition_boundaries_and_reuse():
    reads = []

    def frame(index):
        reads.append(index)
        return np.full((4, 4, 3), [255, 0, 45, 91, 0][index], np.uint8)

    evidence = SceneEvidence(frame, 45)
    assert evidence.check(1, 2) == "checked"
    assert evidence.check(1, 3) == "cut"
    assert evidence.cuts == {3}
    reads.clear()
    assert evidence.check(1, 3) == "cut"
    assert reads == []
    assert evidence.check(3, 5) == "unavailable"
    assert evidence.cuts == {4}


@pytest.mark.parametrize("reason", ["scene_cut_inside_gap", "scene_evidence_unavailable"])
def test_plate_case_preserves_observations_and_routes_unfilled_gap(tmp_path, monkeypatch, reason):
    source = tmp_path / "motion.mp4"
    output = tmp_path / "motion"
    output.mkdir()
    writer = cv.VideoWriter(str(source), cv.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    assert writer.isOpened()
    gap = {10, 11, 12}
    rows = []
    for index in range(36):
        moved = reason == "scene_cut_inside_gap" and index in {11, 12}
        image = np.full((180, 320, 3), 220 if moved else 28, np.uint8)
        left = 40 + round(index * 0.5)
        target = 210 if moved else left
        image[70:90, target : target + 50] = 235
        image[70:90:2, target : target + 50 : 2] = 45
        writer.write(image)
        detections = (
            []
            if index in gap
            else [
                {
                    "category": CATEGORY_PLATE,
                    "detector_id": case_pipeline.plate_detection.DETECTOR_ID,
                    "candidate_id": f"obs-{index}",
                    "bbox_xyxy": [left, 70, left + 50, 90],
                    "score": 0.92,
                }
            ]
        )
        rows.append(json.dumps({"frame_index": index, "detections": detections}))
    writer.release()

    def inject_observations(video, *, output_dir, **options):
        output_dir.mkdir(parents=True)
        (output_dir / "detections.jsonl").write_text("\n".join(rows) + "\n")
        return {"detector_backend": "injected", "frames_processed": 36, "total_detections": 33}

    monkeypatch.setattr(case_pipeline.detection, "run_detection", inject_observations)
    if reason == "scene_evidence_unavailable":
        read = plate_tracking.read_frame
        monkeypatch.setattr(
            plate_tracking,
            "read_frame",
            lambda cap, index: None if index == 11 else read(cap, index),
        )
    info = case_pipeline.media.probe_media(source)
    context = case_pipeline.CaseContext(
        "motion",
        source,
        output,
        info,
        case_pipeline.SourceIdentity.from_video(source, info=info),
        (CATEGORY_PLATE,),
    )
    options = case_pipeline.CasePipelineOptions(plate_model_path=Path("unused.onnx"))
    result = case_pipeline.PlateCategoryAdapter().run(context, options)
    assert {region.source_frame for region in result.privacy_regions} == set(range(36)) - gap
    assert all(
        region.provenance == plate_tracking.PROVENANCE_DETECTOR for region in result.privacy_regions
    )
    assert "plate_review_intervals" in result.blockers
    tasks = json.loads((output / CATEGORY_PLATE / "review/review_tasks.json").read_text())["tasks"]
    assert any(
        reason in task["reason_codes"]
        and task["blocking"]
        and (task["frame_start"], task["frame_end"]) == (10, 12)
        for task in tasks
    )
