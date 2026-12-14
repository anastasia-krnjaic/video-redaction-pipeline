"""Synthetic P1/P2 interventions at the production plate tracking API."""

from dataclasses import replace
from pathlib import Path

from redactor import frame_spans, plate_rendering, plate_tracking, privacy_rendering
from redactor.scene_evidence import VideoFrameProvider

TRACKING = {
    "P1": replace(plate_tracking.default_config(), max_safe_interpolation_gap_seconds=0.0),
    "P2": plate_tracking.default_config(),
}
RENDER = plate_rendering.default_config()


def configuration() -> dict:
    """The renderer pins the default hash. Record the actual tracker separately."""
    evidence = plate_tracking.default_evidence_config()
    return {
        "tracking": {name: config.to_dict() for name, config in TRACKING.items()},
        "tracking_hashes": {name: config.configuration_hash() for name, config in TRACKING.items()},
        "shared_evidence": evidence.to_dict(),
        "shared_evidence_hash": evidence.configuration_hash(),
        "renderer": RENDER.to_dict(),
        "renderer_hash": RENDER.configuration_hash(),
        "spot_check_count": plate_rendering.DEFAULT_SPOT_CHECK_COUNT,
    }


def run(
    variant: str,
    source: Path,
    observations: Path,
    work: Path,
    count: int,
    fail_frame: int | None = None,
) -> dict:
    config = TRACKING[variant]
    if frame_spans.jsonl_frame_indices(observations) != list(range(count)):
        raise ValueError("Expected one injection record per source frame, including empty frames")
    by_frame, rejected = plate_tracking.load_plate_detection_records(
        observations, width=320, height=180, config=config
    )
    # Failure is confined to the scene reader. Source and renderer stay intact.
    with VideoFrameProvider(source) as provider:
        result = plate_tracking.track_plate_observations(
            by_frame,
            config=config,
            rejected_proposals=rejected,
            width=320,
            height=180,
            frame_count=count,
            fps=30.0,
            source_video=source if fail_frame is None else None,
            frame_reader=lambda i: None if i == fail_frame else provider.frame(i),
        )

    # Retain all frames, including rejected and review-only tracks. Only the
    # production eligibility adapter can contribute to the plate preview.
    path = work / "tracks.jsonl"
    plate_tracking.write_tracks_jsonl(
        path, result.frame_tracks, count, detector_frame_indices=list(by_frame)
    )
    rows = plate_rendering.load_track_rows(path)
    eligible = plate_rendering.eligible_regions_from_rows(rows, config=RENDER)
    intervals = [item.to_dict() for item in result.review_intervals]
    tasks = plate_rendering.build_plate_review_tasks(
        rows,
        intervals,
        source_frame_count=count,
        spot_check_count=plate_rendering.DEFAULT_SPOT_CHECK_COUNT,
    )
    span = frame_spans.build_frame_span_report(
        plate_rendering.track_available_source_frame_indices(rows), source_frame_count=count
    )
    plans = {
        mode: plate_rendering.validate_plate_render_plan(
            eligible,
            intervals,
            mode=mode,
            frame_width=320,
            frame_height=180,
            frame_span_report=span,
        )
        for mode in (plate_rendering.MODE_PREVIEW, plate_rendering.MODE_REVIEWED_FINAL)
    }
    preview = plans[plate_rendering.MODE_PREVIEW]
    if not preview["render_allowed"] or preview["invalid_region_count"]:
        raise ValueError(f"Invalid plate preview plan: {preview['reasons']}")
    return {
        "regions": [_region(region) for region in eligible],
        "tracks": [track.to_summary_dict() for track in result.tracks],
        "rejected_proposals": [item.to_dict() for item in result.rejected_proposals],
        "gaps": [item.to_dict() for item in result.gap_decisions],
        "stitches": result.stitch_decisions,
        "tracking_hash": config.configuration_hash(),
        "evidence_hash": result.evidence_configuration_hash,
        "association_frames": result.max_association_gap_frames,
        "interpolation_frames": result.max_safe_interpolation_gap_frames,
        "flags": [
            {
                "start": item.frame_start,
                "end": item.frame_end,
                "blocking": item.blocking,
                "reasons": list(item.reason_codes),
                "tracks": item.to_dict()["track_uids"],
            }
            for item in result.review_intervals
        ],
        "tasks": [
            {
                "id": task.review_task_id,
                "start": task.frame_start,
                "end": task.frame_end,
                "blocking": task.blocking,
                "reasons": list(task.reason_codes),
                "tracks": list(task.track_uids),
                "spot": task.source_stage == "random_audit",
                "technical_only": task.technical_only,
            }
            for task in tasks
        ],
        "plans": plans,
        "eligible_plan_sha256": privacy_rendering.plan_sha256(
            plate_rendering.regions_by_frame_for_rendering(eligible), RENDER.render_settings()
        ),
        "blocked": not plans[plate_rendering.MODE_REVIEWED_FINAL]["render_allowed"],
    }


def _region(region: plate_rendering.PlateRenderRegion) -> dict:
    kind = {
        plate_tracking.PROVENANCE_DETECTOR: "strong",
        plate_tracking.PROVENANCE_INTERPOLATION: "interpolation",
    }[region.provenance]
    ids = region.source_record["source_candidate_ids"]
    return {
        "frame": region.frame_index,
        "box": list(region.bbox_xyxy),
        "kind": kind,
        "candidate": False,
        "track": region.track_uid,
        "provenance": region.provenance,
        "score": region.score,
        "candidate_id": ids[0] if kind == "strong" else None,
        "source_candidate_ids": ids,
        "anchor_frames": region.source_record["anchor_frames"],
    }
