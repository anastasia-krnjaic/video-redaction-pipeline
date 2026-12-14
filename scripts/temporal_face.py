"""Synthetic F1–F3 interventions at production face tracker and case-policy APIs."""

from dataclasses import asdict
from pathlib import Path

from redactor import (
    face_policy,
    face_rendering,
    frame_spans,
    media,
    privacy_gap_recovery,
    rendering,
    review_bundle,
    tracking,
)
from redactor.scene_evidence import SceneEvidence, VideoFrameProvider

FPS = 30.0
GAP = tracking.seconds_to_frames(tracking.DEFAULT_MAX_GAP_SECONDS, FPS)
TAIL = tracking.seconds_to_frames(tracking.DEFAULT_MAX_TAIL_PREDICTION_SECONDS, FPS)
# run_tracking also uses the backward window. build_tracks alone would change
# the association reach when interpolation is removed.
ASSOCIATION = tracking.AssociationSettings(
    tracking.DEFAULT_ASSOCIATION_IOU_THRESHOLD,
    tracking.DEFAULT_ASSOCIATION_CENTER_DISTANCE,
    max(
        tracking.DEFAULT_CONFIRMATION_WINDOW,
        GAP + 1,
        tracking.seconds_to_frames(tracking.DEFAULT_BACKWARD_SECONDS, FPS),
        1,
    ),
)
QUALITY = tracking.QualitySettings(
    tracking.DEFAULT_MIN_OBSERVED_HITS,
    tracking.DEFAULT_MIN_STRONG_HITS,
    tracking.DEFAULT_CONFIRMATION_WINDOW,
    tracking.DEFAULT_MIN_AUTO_MEDIAN_SCORE,
    tracking.DEFAULT_MAX_AUTO_SYNTHETIC_FRACTION,
    tracking.DEFAULT_MIN_AUTO_AREA_FRACTION,
    tracking.DEFAULT_MAX_AUTO_AREA_FRACTION,
)
TRACKING = {
    variant: {"max_gap_frames": gap, "max_tail_prediction_frames": tail}
    for variant, gap, tail in (("F1", 0, 0), ("F2", GAP, TAIL), ("F3", GAP, TAIL))
}
COMPILER = face_policy.PolicyCompilerSettings()
REVIEW = review_bundle.ReviewBundleConfig(generate_visuals=False)
KINDS = {
    "observed_strong": "strong",
    "observed_weak": "weak",
    "interpolated": "interpolation",
    "predicted": "prediction",
    None: "recovery",
}


def configuration() -> dict:
    return {
        "tracking": TRACKING,
        "association": asdict(ASSOCIATION),
        "quality": asdict(QUALITY),
        "weak_threshold": tracking.DEFAULT_WEAK_THRESHOLD,
        "strong_threshold": tracking.DEFAULT_STRONG_THRESHOLD,
        "scene_cut_mean_delta": tracking.DEFAULT_SCENE_CUT_MEAN_DELTA,
        "F3_policy": face_policy.MODE_REDACT_ALL,
        "F3_compiler": asdict(COMPILER),
        "F3_review": asdict(REVIEW),
        "renderer": asdict(face_policy.DEFAULT_PREVIEW_RENDER_SETTINGS),
    }


def run(
    variant: str,
    source: Path,
    observations: Path,
    work: Path,
    count: int,
    fail_frame: int | None = None,
) -> dict:
    if frame_spans.jsonl_frame_indices(observations) != list(range(count)):
        raise ValueError("Expected one injection record per source frame, including empty frames")
    detections = tracking.load_detection_records(
        observations, weak_threshold=tracking.DEFAULT_WEAK_THRESHOLD
    )
    with VideoFrameProvider(source) as provider:
        result = tracking.build_tracks(
            detections,
            manual_seeds={},
            frame_count=count,
            fps=FPS,
            width=320,
            height=180,
            strong_threshold=tracking.DEFAULT_STRONG_THRESHOLD,
            quality_settings=QUALITY,
            association_settings=ASSOCIATION,
            scene_evidence=SceneEvidence(
                lambda i: None if i == fail_frame else provider.frame(i),
                tracking.DEFAULT_SCENE_CUT_MEAN_DELTA,
            ),
            **TRACKING[variant],
        )
    # Retain the complete ordinary evidence, including rejected proposals.
    tracks = work / "tracks.jsonl"
    with tracks.open("x", encoding="utf-8") as stream:
        for frame, boxes in result.frame_boxes.items():
            tracking.write_frame_record(stream, frame, boxes)
    flags = [
        {"start": f.frame_start, "end": f.frame_end, "track": f.track_id, "reasons": [f.type]}
        for f in result.review_flags
    ]
    output = {
        "tracks": [q.to_dict() for q in result.track_qualities],
        "flags": flags,
        "tasks": None,
        "blocked": None,
        "association_frames": ASSOCIATION.max_frame_distance,
        "interpolation_frames": TRACKING[variant]["max_gap_frames"],
        "tail_frames": TRACKING[variant]["max_tail_prediction_frames"],
    }
    if variant != "F3":
        output["regions"] = [
            {
                "frame": frame,
                "box": list(box.bbox_xyxy),
                "kind": KINDS[box.provenance],
                "candidate": False,
                "track": str(box.track_id),
                "provenance": box.provenance,
                "candidate_id": box.candidate_id if box.score is not None else None,
                "detector_id": box.detector_id,
                "score": box.score,
                "render_order": index,
            }
            for frame, boxes in result.frame_boxes.items()
            for index, box in enumerate(boxes)
            if box.render_eligible
        ]
        return output

    # The injected short-gap failure must reach the compiler via the tracker
    # veto. This fixture never substitutes corrupted media for the source.
    if fail_frame is not None and not any(
        f.type == tracking.SCENE_UNAVAILABLE and f.frame_start <= fail_frame <= f.frame_end
        for f in result.review_flags
    ):
        raise ValueError("Missing short-gap tracker veto for injected scene failure")
    quality = work / "track_quality.json"
    tracking.write_track_quality(quality, result.track_qualities)
    inputs = {"tracks_path": tracks, "track_quality_path": quality}
    identity = {"source_video_hash": media.sha256_file(source), "source_frame_count": count}
    case_id = "synthetic_face_" + media.sha256_file(observations)[:16]
    policy = face_policy.policy_from_census(
        case_id=case_id, census=face_policy.build_track_census(**inputs, **identity), **identity
    )
    compiled = face_policy.compile_policy(source, **inputs, policy=policy, settings=COMPILER)
    path = work / "privacy_regions.jsonl"
    privacy_gap_recovery.write_privacy_regions(path, compiled.privacy_regions_by_frame)
    privacy = rendering.load_privacy_regions(path)
    gaps = [decision.to_dict() for decision in compiled.interval_decisions]
    plans = {
        mode: rendering.validate_render_plan(
            privacy, gaps, mode=mode, frame_width=320, frame_height=180
        )
        for mode in (rendering.MODE_PREVIEW, rendering.MODE_FINAL)
    }
    if plans[rendering.MODE_PREVIEW]["invalid_box_count"]:
        raise ValueError("Invalid face preview boxes")
    flags.extend(
        {
            "start": d.frame_start,
            "end": d.frame_end,
            "tracks": list(d.target_track_ids),
            "reasons": d.reasons,
            "status": d.status,
        }
        for d in compiled.interval_decisions
        if d.status in {"needs_review", "rejected"}
    )
    return {
        **output,
        "regions": _regions(privacy, compiled),
        "gaps": gaps,
        "policy": policy.to_dict(),
        "plans": plans,
        "blocked": plans[rendering.MODE_FINAL]["final_export_blocked"],
        "tasks": _tasks(policy, privacy, gaps, result),
    }


def _regions(privacy, compiled) -> list[dict]:
    """Partition actual preview records. Being renderable does not approve a bridge."""
    accepted = {
        (track, region.frame_index)
        for d in compiled.interval_decisions
        if d.status
        in {
            privacy_gap_recovery.DECISION_ACCEPTED_AUTOMATICALLY,
            privacy_gap_recovery.DECISION_ACCEPTED_AFTER_REFINEMENT,
        }
        for track in d.target_track_ids
        for region in d.regions
    }
    regions = []
    for record in face_rendering.face_privacy_region_records_from_input(privacy):
        src = record.source_record
        [track] = src["target_track_ids"]
        provenance = src["source_track_provenance"]
        metrics = src["metrics"]
        candidate = track in compiled.unresolved_policy_assignments or (
            provenance is None and (track, record.source_frame) not in accepted
        )
        regions.append(
            {
                "frame": record.source_frame,
                "box": list(record.bbox_xyxy),
                "kind": KINDS[provenance],
                "candidate": candidate,
                "track": str(track),
                "provenance": record.provenance,
                "source_track_provenance": provenance,
                "candidate_id": metrics.get("candidate_id")
                if metrics.get("score") is not None
                else None,
                "detector_id": metrics.get("detector_id"),
                "score": metrics.get("score"),
                "anchor_frames": src["source_anchor_frames"],
                "reasons": src["reasons"],
                "render_order": src["render_order"],
            }
        )
    return regions


def _tasks(policy, privacy, gaps, result) -> list[dict]:
    """Production pre-render task grouping, including deterministic spot checks."""
    context = dict(
        case_id=policy.case_id, source_video_hash=policy.source_video_hash, fps=FPS, config=REVIEW
    )
    drafts = review_bundle.build_review_drafts(
        **context,
        frame_count=policy.source_frame_count,
        privacy_input=privacy,
        intervals=gaps,
        track_quality={"tracks": [q.to_dict() for q in result.track_qualities]},
        track_review_flags={"review_flags": [f.to_dict() for f in result.review_flags]},
        track_review_windows={"review_windows": [w.to_dict() for w in result.review_windows]},
        render_manifest={},
        render_validation={},
        evaluation_payload={},
        ground_truth={},
        reviewer_findings={},
    )
    items = review_bundle.review_items_from_drafts(drafts, **context, created_at="")
    payload = review_bundle.reviewer_tasks_payload(
        {"case_id": policy.case_id, "items": items}, config=REVIEW, fps=FPS
    )
    return [
        {
            "id": task["reviewer_task_id"],
            "start": task["frame_start"],
            "end": task["frame_end"],
            "blocking": task["final_export_blocking"],
            "reasons": task["raw_reason_codes"],
            "category": task["category"],
            "spot": task["category"] == "optional_spot_check",
            "technical_only": False,
        }
        for task in payload["reviewer_tasks"]
    ]
