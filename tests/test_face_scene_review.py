import json
from pathlib import Path

import cv2 as cv
import numpy as np

from redactor import case_pipeline, detection, media, privacy_gap_recovery
from redactor.privacy_records import CATEGORY_FACE


def test_face_cut_veto_reaches_policy_render_and_review_task(tmp_path: Path) -> None:
    source = tmp_path / "return.mp4"
    observations = tmp_path / "observations.jsonl"
    output = tmp_path / "return"
    gap = {10, 11, 12}
    writer = cv.VideoWriter(str(source), cv.VideoWriter_fourcc(*"mp4v"), 30, (320, 180))
    assert writer.isOpened()
    try:
        with observations.open("w", encoding="utf-8") as stream:
            for index in range(36):
                image = np.full((180, 320, 3), 220 if index in {11, 12} else 28, np.uint8)
                left = 40 + round(index * 0.5)
                image[70:102, left : left + 32] = 235
                image[70:102:4, left : left + 32] = 45
                writer.write(image)
                detections = []
                if index not in gap:
                    detections.append(
                        {
                            "category": CATEGORY_FACE,
                            "detector_id": detection.DETECTOR_BACKEND_ADAS,
                            "candidate_id": f"synthetic-{index}",
                            "bbox_xyxy": [left, 70, left + 32, 102],
                            "score": 0.92,
                        }
                    )
                stream.write(json.dumps({"frame_index": index, "detections": detections}) + "\n")
    finally:
        writer.release()

    info = media.probe_media(source)
    context = case_pipeline.CaseContext(
        case_id=output.name,
        source_video=source,
        output_dir=output,
        source_info=info,
        source_identity=case_pipeline.SourceIdentity.from_video(source, info=info),
        selected_categories=(CATEGORY_FACE,),
    )
    options = case_pipeline.CasePipelineOptions(face_detections_path=observations)
    result = case_pipeline.FaceCategoryAdapter().run(context, options)

    assert {region.source_frame for region in result.privacy_regions} == set(range(36)) - gap
    assert all(
        region.provenance == privacy_gap_recovery.PROVENANCE_DETECTOR
        for region in result.privacy_regions
    )
    quality = json.loads((output / "tracking/track_quality.json").read_text())
    [flag] = quality["tracks"][0]["blocked_intervals"]
    assert flag["type"] == "scene_cut_inside_gap"
    assert (flag["frame_start"], flag["frame_end"]) == (10, 12)
    policy = json.loads((output / "privacy_regions/interval_decisions.json").read_text())
    [decision] = policy["interval_decisions"]
    assert (decision["frame_start"], decision["frame_end"]) == (10, 12)
    assert decision["status"] == "needs_review"
    assert decision["unresolved_frames"] == 3 and decision["recovered_frames"] == 0
    assert "scene_cut_inside_gap" in decision["reasons"]
    tasks = json.loads((output / "review/review_tasks.json").read_text())["reviewer_tasks"]
    assert any(
        task["category"] == "action_required"
        and task["requires_decision"]
        and task["final_export_blocking"]
        and {"scene_cut_inside_gap", "needs_review_interval"} <= set(task["raw_reason_codes"])
        and task["frame_start"] <= decision["frame_start"]
        and task["frame_end"] >= decision["frame_end"]
        for task in tasks
    )
    assert result.summary["legacy_face_final_status"] == "blocked_review_required"
