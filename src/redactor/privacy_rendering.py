from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO

import cv2 as cv
import numpy as np

from redactor import media, rendering
from redactor.detection import rational_to_float
from redactor.privacy_records import PrivacyRegionRecord

CORRESPONDENCE_VERSION = "source_render_replay.v1"
SCHEMA_VERSION = "privacy_rendering_core.v1"
AUDIO_POLICY_VIDEO_DURATION_AUTHORITATIVE = "video_duration_authoritative"
FULL_SPAN_TIMESTAMP_TOLERANCE_SECONDS = 0.05

Box = tuple[int, int, int, int]


def regions_by_frame(
    records: list[PrivacyRegionRecord],
) -> dict[int, list[rendering.RenderRegion]]:
    grouped: dict[int, list[rendering.RenderRegion]] = {}
    for record in sorted(
        records,
        key=lambda item: (
            item.source_frame,
            item.category,
            render_order(item),
            item.object_id or "",
            item.provenance,
            item.bbox_xyxy or (-1, -1, -1, -1),
        ),
    ):
        grouped.setdefault(record.source_frame, []).append(record.to_render_region())
    return grouped


def render_order(record: PrivacyRegionRecord) -> int:
    value = record.source_record.get("render_order", 0)
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def provenance_counts(records: list[PrivacyRegionRecord]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for record in records:
        counts[record.provenance] = counts.get(record.provenance, 0) + 1
    return dict(sorted(counts.items()))


def sequential_video_summary(path: Path) -> dict[str, Any]:
    capture = cv.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"could not open video: {path}")

    frame_count = 0
    first_timestamp: float | None = None
    last_timestamp: float | None = None
    width: int | None = None
    height: int | None = None
    max_pixel_value = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            timestamp = capture.get(cv.CAP_PROP_POS_MSEC)
            timestamp_seconds = round(timestamp / 1000.0, 6) if np.isfinite(timestamp) else None
            if frame_count == 0:
                first_timestamp = timestamp_seconds
                height, width = frame.shape[:2]
            last_timestamp = timestamp_seconds
            max_pixel_value = max(max_pixel_value, int(frame.max()))
            frame_count += 1
    finally:
        capture.release()

    return {
        "decoded_frame_count": frame_count,
        "first_timestamp": first_timestamp,
        "has_non_black_frame": max_pixel_value > 0,
        "height": height,
        "last_timestamp": last_timestamp,
        "max_pixel_value": max_pixel_value,
        "path": path.as_posix(),
        "width": width,
    }


def validate_full_span_output(
    source_video: Path,
    output_video: Path,
    *,
    expected_frame_count: int,
    expected_width: int,
    expected_height: int,
    expected_fps: float,
    source_has_audio: bool,
) -> dict[str, Any]:
    source_summary = sequential_video_summary(source_video)
    output_summary = sequential_video_summary(output_video)
    output_info = media.probe_media(output_video)
    output_fps = rational_to_float(output_info.video_stream.nominal_frame_rate) or 0.0
    browser_compatible = (
        output_info.video_stream.codec == "h264"
        and output_info.video_stream.pixel_format == "yuv420p"
    )
    source_count_ok = source_summary["decoded_frame_count"] == expected_frame_count
    output_count_ok = output_summary["decoded_frame_count"] == expected_frame_count
    dimensions_ok = (
        output_summary["width"] == expected_width
        and output_summary["height"] == expected_height
        and output_info.video_stream.width == expected_width
        and output_info.video_stream.height == expected_height
    )
    fps_ok = abs(output_fps - expected_fps) <= 0.01
    first_timestamp_ok = _timestamps_close(
        source_summary["first_timestamp"],
        output_summary["first_timestamp"],
    )
    last_timestamp_ok = _timestamps_close(
        source_summary["last_timestamp"],
        output_summary["last_timestamp"],
    )
    audio_ok = (output_info.audio_stream is not None) if source_has_audio else True
    non_black_ok = bool(output_summary["has_non_black_frame"]) or not bool(
        source_summary["has_non_black_frame"]
    )
    passed = all(
        [
            browser_compatible,
            source_count_ok,
            output_count_ok,
            dimensions_ok,
            fps_ok,
            first_timestamp_ok,
            last_timestamp_ok,
            audio_ok,
            non_black_ok,
        ]
    )
    return {
        "audio_ok": audio_ok,
        "browser_compatible": browser_compatible,
        "dimensions_ok": dimensions_ok,
        "expected_frame_count": expected_frame_count,
        "expected_fps": round(expected_fps, 6),
        "expected_height": expected_height,
        "expected_width": expected_width,
        "first_timestamp_ok": first_timestamp_ok,
        "fps_ok": fps_ok,
        "last_timestamp_ok": last_timestamp_ok,
        "non_black_ok": non_black_ok,
        "output_audio_present": output_info.audio_stream is not None,
        "output_summary": output_summary,
        "passed": passed,
        "source_count_ok": source_count_ok,
        "source_summary": source_summary,
        "timestamp_tolerance_seconds": FULL_SPAN_TIMESTAMP_TOLERANCE_SECONDS,
        "video_duration_authoritative": True,
    }


def render_privacy_video(
    source_video: Path,
    output_video: Path,
    regions: dict[int, list[rendering.RenderRegion]],
    *,
    settings: rendering.RenderSettings,
    fps: float,
    width: int,
    height: int,
    source_has_audio: bool,
    overwrite: bool,
    log_path: Path | None = None,
    video_codec: str = "libx264",
    pixel_format: str = "yuv420p",
    movflags: str = "+faststart",
    partial_processing_label: bool = False,
) -> tuple[int, int, str]:
    if output_video.exists() and not overwrite:
        raise FileExistsError(f"{output_video} already exists; pass --overwrite to replace it")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    capture = cv.VideoCapture(str(source_video))
    rendered_frames = 0
    rendered_regions = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"could not open video: {source_video}")
        with TemporaryDirectory(dir=output_video.parent) as work:
            h264_path = Path(work) / "output.mp4"
            with video_pipe(
                h264_path,
                width=width,
                height=height,
                fps=fps,
                task_clip=False,
                audio_source=source_video if source_has_audio else None,
                video_codec=video_codec,
                pixel_format=pixel_format,
                movflags=movflags,
            ) as writer:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if frame.shape != (height, width, 3):
                        raise ValueError("render dimensions do not match source")
                    redacted = rendering.render_frame(frame, rendered_frames, regions, settings)
                    if partial_processing_label:
                        draw_partial_processing_label(redacted)
                    rendered_regions += rendering.count_renderable_regions(
                        regions.get(rendered_frames, []),
                        frame_width=width,
                        frame_height=height,
                        settings=settings,
                    )
                    writer.write(redacted.tobytes())
                    rendered_frames += 1
            h264_path.replace(output_video)
    finally:
        capture.release()
    audio_handling = (
        "source_audio_muxed_from_input_video_duration_authoritative"
        if source_has_audio
        else "source_had_no_audio"
    )
    if log_path is not None:
        append_jsonl(
            log_path,
            {
                "audio_handling": audio_handling,
                "event": "render_finished",
                "output_video": output_video.name,
                "rendered_frames": rendered_frames,
                "rendered_regions": rendered_regions,
                "schema_version": SCHEMA_VERSION,
            },
        )
    return rendered_frames, rendered_regions, audio_handling


def _timestamps_close(left: float | None, right: float | None) -> bool:
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    return abs(left - right) <= FULL_SPAN_TIMESTAMP_TOLERANCE_SECONDS


@contextmanager
def video_pipe(
    path: Path,
    *,
    width: int,
    height: int,
    fps: float,
    task_clip: bool,
    audio_source: Path | None = None,
    start_frame: int = 0,
    frame_count: int | None = None,
    video_codec: str = "libx264",
    pixel_format: str = "yuv420p",
    movflags: str = "+faststart",
) -> Iterator[BinaryIO]:
    """One BGR -> H.264 encode. Use the same deterministic video profile for replay."""
    command = [
        media.executable_path("ffmpeg"),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
    ]
    if audio_source is not None:
        if task_clip and frame_count is not None:
            command += ["-ss", f"{start_frame / fps:.6f}", "-t", f"{frame_count / fps:.6f}"]
        command += ["-i", str(audio_source)]
    command += ["-map", "0:v:0"]
    if audio_source is not None:
        command += ["-map", "1:a:0?", "-c:a", "aac", "-b:a", "128k"]
    command += [
        "-c:v",
        video_codec,
        "-preset",
        "veryfast",
        "-threads:v",
        "1",
        "-crf",
        "20" if task_clip else "23",
        "-pix_fmt",
        pixel_format,
        "-movflags",
        movflags,
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        assert process.stdin is not None
        with process.stdin:
            yield process.stdin
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)


def plan_sha256(
    regions: dict[int, list[rendering.RenderRegion]], settings: rendering.RenderSettings | None
) -> str:
    """Bind frame keys and ordered effective geometry including renderer tie breaks."""
    digest = hashlib.sha256(
        json.dumps(asdict(settings) if settings else None, sort_keys=True).encode()
    )
    for index in sorted(regions):
        for region in regions[index]:
            if region.is_renderable:
                digest.update(
                    json.dumps([index, region.bbox_xyxy, rendering.render_order(region)]).encode()
                )
    return digest.hexdigest()


@contextmanager
def reference_video(
    source_video: Path,
    regions: dict[int, list[rendering.RenderRegion]],
    *,
    settings: rendering.RenderSettings | None,
    expected_frame_count: int,
    fps: float,
    start_frame: int,
    task_clip: bool,
) -> Iterator[Path]:
    """Reconstruct the selected span from the source, never from the candidate."""
    with TemporaryDirectory(prefix="redactor-reference-") as directory:
        reference = Path(directory) / "expected.mp4"
        source = cv.VideoCapture(str(source_video))
        try:
            if not source.isOpened() or (
                start_frame
                and (
                    not source.set(cv.CAP_PROP_POS_FRAMES, start_frame)
                    or source.get(cv.CAP_PROP_POS_FRAMES) != start_frame
                )
            ):
                raise ValueError("source interval unavailable")
            width = int(source.get(cv.CAP_PROP_FRAME_WIDTH))
            height = int(source.get(cv.CAP_PROP_FRAME_HEIGHT))
            with video_pipe(
                reference, width=width, height=height, fps=fps, task_clip=task_clip
            ) as stream:
                for index in range(start_frame, start_frame + expected_frame_count):
                    ok, raw = source.read()
                    if not ok or raw.shape != (height, width, 3):
                        raise ValueError(f"source frame unavailable: {index}")
                    expected = (
                        rendering.render_frame(raw, index, regions, settings)
                        if settings is not None
                        else raw
                    )
                    stream.write(expected.tobytes())
                if not task_clip and source.read()[0]:
                    raise ValueError("source exceeds expected span")
        finally:
            source.release()
        yield reference


def verify_correspondence(
    source_video: Path,
    output_video: Path,
    regions: dict[int, list[rendering.RenderRegion]],
    *,
    settings: rendering.RenderSettings | None,
    expected_frame_count: int,
    fps: float,
    start_frame: int = 0,
    task_clip: bool = False,
) -> dict[str, Any]:
    """Replay trusted frames, then compare every decoded pixel, including unmasked frames.

    This is a local encoder contract, not a perceptual score for independent transcodes.
    The candidate supplies neither reference pixels, source timing nor encoder policy.
    """
    result = {
        "schema_version": CORRESPONDENCE_VERSION,
        "source_sha256": media.sha256_file(source_video),
        "output_sha256": media.sha256_file(output_video),
        "plan_sha256": plan_sha256(regions, settings),
        "start_frame": start_frame,
        "expected_frame_count": expected_frame_count,
        "fps": fps,
        "task_clip": task_clip,
        "checked_frame_count": 0,
        "passed": False,
        "comparison": "all_decoded_bgr_pixels",
    }
    if expected_frame_count <= 0 or start_frame < 0 or fps <= 0:
        return result | {"error": "invalid source interval"}
    with reference_video(
        source_video,
        regions,
        settings=settings,
        expected_frame_count=expected_frame_count,
        start_frame=start_frame,
        fps=fps,
        task_clip=task_clip,
    ) as reference:
        decoded = cv.VideoCapture(str(reference))
        candidate = cv.VideoCapture(str(output_video))
        try:
            mismatches = 0
            for offset in range(expected_frame_count):
                expected_ok, expected = decoded.read()
                actual_ok, actual = candidate.read()
                if not expected_ok or not actual_ok or actual.shape != expected.shape:
                    return result | {"error": "missing or inconsistent decoded frame"}
                result["checked_frame_count"] = offset + 1
                if not np.array_equal(expected, actual):
                    result.setdefault("first_mismatch_source_frame", start_frame + offset)
                    mismatches += 1
            if candidate.read()[0] or decoded.read()[0]:
                return result | {"error": "unexpected extra frame"}
        finally:
            decoded.release()
            candidate.release()
    if mismatches:
        return result | {"error": "source-bound render mismatch", "mismatch_count": mismatches}
    if (
        media.sha256_file(source_video) != result["source_sha256"]
        or media.sha256_file(output_video) != result["output_sha256"]
    ):
        return result | {"error": "media changed during verification"}
    return result | {"passed": True}


def verify_rendered_regions(
    source_video: Path,
    output_video: Path,
    regions: list[rendering.RenderRegion],
    *,
    settings: rendering.RenderSettings,
    frame_width: int,
    frame_height: int,
    max_failures_reported: int = 50,
) -> dict[str, Any]:
    expected_by_frame: dict[int, list[rendering.RenderRegion]] = {}
    for region in regions:
        if region.is_renderable:
            expected_by_frame.setdefault(region.frame_index, []).append(region)
    expected_frames = set(expected_by_frame)
    if not expected_frames:
        return {
            "expected_region_count": 0,
            "expected_region_frames": 0,
            "missing_rendered_region_count": 0,
            "missing_rendered_regions": [],
            "passed": True,
            "verified_region_count": 0,
            "verified_region_frames": 0,
        }

    source_capture = cv.VideoCapture(str(source_video))
    output_capture = cv.VideoCapture(str(output_video))
    if not source_capture.isOpened() or not output_capture.isOpened():
        source_capture.release()
        output_capture.release()
        raise ValueError("could not open source or rendered video for region verification")

    missing: list[dict[str, Any]] = []
    verified_regions = 0
    verified_frames: set[int] = set()
    frame_index = 0
    try:
        while True:
            source_ok, source_frame = source_capture.read()
            output_ok, output_frame = output_capture.read()
            if not source_ok or not output_ok:
                break
            if frame_index in expected_frames:
                frame_has_verified_region = False
                for region in expected_by_frame[frame_index]:
                    box = rendering.expanded_clipped_box(
                        region.bbox_xyxy,
                        frame_width=frame_width,
                        frame_height=frame_height,
                        margin_pixels=settings.margin_pixels,
                        margin_fraction=settings.margin_fraction,
                    )
                    if box is None:
                        append_missing(missing, region, "invalid_expanded_box", None)
                        continue
                    metrics = localized_change_metrics(source_frame, output_frame, box)
                    if metrics["region_changed"]:
                        verified_regions += 1
                        frame_has_verified_region = True
                    else:
                        append_missing(
                            missing,
                            region,
                            "expected_region_not_visibly_redacted",
                            metrics | {"expanded_bbox_xyxy": list(box)},
                        )
                if frame_has_verified_region:
                    verified_frames.add(frame_index)
            frame_index += 1
    finally:
        source_capture.release()
        output_capture.release()

    for expected_frame in sorted(frame for frame in expected_frames if frame >= frame_index):
        for region in expected_by_frame[expected_frame]:
            append_missing(missing, region, "expected_frame_not_decoded", None)

    expected_region_count = sum(len(items) for items in expected_by_frame.values())
    missing_count = max(0, expected_region_count - verified_regions)
    return {
        "expected_region_count": expected_region_count,
        "expected_region_frames": len(expected_frames),
        "missing_rendered_region_count": missing_count,
        "missing_rendered_regions": missing[:max_failures_reported],
        "passed": missing_count == 0,
        "verified_region_count": verified_regions,
        "verified_region_frames": len(verified_frames),
    }


def localized_change_metrics(
    original: np.ndarray,
    rendered: np.ndarray,
    box: Box,
) -> dict[str, Any]:
    x1, y1, x2, y2 = box
    original_roi = original[y1:y2, x1:x2]
    rendered_roi = rendered[y1:y2, x1:x2]
    if original_roi.size == 0 or rendered_roi.size == 0:
        return {
            "changed_pixel_fraction": 0.0,
            "mean_absdiff": 0.0,
            "region_changed": False,
        }
    diff = cv.absdiff(original_roi, rendered_roi)
    gray = cv.cvtColor(diff, cv.COLOR_BGR2GRAY)
    changed_fraction = float(
        np.count_nonzero(gray > rendering.REDACTION_DIFF_VISIBILITY_THRESHOLD) / gray.size
    )
    mean_absdiff = float(gray.mean())
    return {
        "changed_pixel_fraction": round(changed_fraction, 6),
        "mean_absdiff": round(mean_absdiff, 6),
        "region_changed": rendering.region_changed_enough(original_roi, rendered_roi),
    }


def append_missing(
    missing: list[dict[str, Any]],
    region: rendering.RenderRegion,
    reason: str,
    metrics: dict[str, Any] | None,
) -> None:
    source = region.source_record
    item = {
        "bbox_xyxy": list(region.bbox_xyxy) if region.bbox_xyxy is not None else None,
        "category": source.get("category"),
        "frame_index": region.frame_index,
        "object_id": source.get("object_id") or source.get("track_uid"),
        "reason": reason,
        "track_uid": source.get("track_uid"),
    }
    if metrics:
        item.update(metrics)
    missing.append(item)


def draw_partial_processing_label(frame: np.ndarray) -> None:
    cv.rectangle(frame, (16, 16), (470, 58), (0, 0, 0), -1)
    cv.putText(
        frame,
        "PARTIAL PROCESSING - NOT FINAL",
        (28, 45),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
        cv.LINE_AA,
    )


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
