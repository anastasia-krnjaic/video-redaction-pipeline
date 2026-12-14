"""Invented sources only. No detector, session, model or historical media."""

import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from redactor import media, privacy_rendering, rendering, review_bundle

WIDTH, HEIGHT, FPS = 192, 128, 12
COUNT = 12
CONFIG = review_bundle.ReviewRenderConfig(margin_fraction=0)
SETTINGS = CONFIG.render_settings()


def write_source(path, frames, *, audio=False):
    command = [
        media.executable_path("ffmpeg"),
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
    ]
    if audio:
        command.extend(["-f", "lavfi", "-i", "sine=frequency=512:duration=1", "-c:a", "aac"])
    command.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-qp", "0", "-g", "1", str(path)])
    subprocess.run(command, input=b"".join(frame.tobytes() for frame in frames), check=True)
    return path


def mask_plan(box):
    return {
        index: [rendering.RenderRegion(index, box, "invented", "covered", {})]
        for index in range(COUNT)
    }


def task(source, output, plan, *, start=0, stop=COUNT, audio=False):
    return review_bundle.render_review_clip_by_frames(
        source,
        output,
        start,
        stop - 1,
        fps=FPS,
        width=WIDTH,
        height=HEIGHT,
        source_has_audio=audio,
        role="automatic",
        regions_by_frame=plan,
        settings=SETTINGS,
        privacy_regions_path=None,
        interval_decisions_path=None,
        renderer_config=CONFIG.payload(),
        renderer_config_hash=CONFIG.stable_hash(),
        overwrite=False,
    )


def checker(phase):
    rows, columns = np.indices((HEIGHT, WIDTH))
    gray = np.where((rows + columns + phase) % 2, 224, 32).astype(np.uint8)
    return cv.cvtColor(gray, cv.COLOR_GRAY2BGR)


def test_full_mask_removes_motion_with_independent_expected_pixels(tmp_path: Path):
    source = write_source(tmp_path / "source.mp4", [checker(i) for i in range(COUNT)])
    output = tmp_path / "correct.mp4"
    plan = mask_plan((0, 0, WIDTH, HEIGHT))
    audit = task(source, output, plan)["decoded_visual_content_validation"]
    assert not audit["all_sampled_source_frames_identical"]
    assert audit["all_decoded_frames_identical"] and audit["passed"]
    assert audit["correspondence"]["checked_frame_count"] == COUNT
    # Each 16x16 cell's central four samples have two dark and two light values.
    # Account for color conversion on BOTH decodes without calling render_frame.
    raw = review_bundle.decode_video_frames(source)[0]
    center = raw[7:9, 7:9].mean(axis=(0, 1))
    solid = np.full_like(raw, np.floor(center + 0.5))
    independent = tmp_path / "independent.mp4"
    with privacy_rendering.video_pipe(
        independent, width=WIDTH, height=HEIGHT, fps=FPS, task_clip=True
    ) as stream:
        for _ in range(COUNT):
            stream.write(solid.tobytes())
    expected = review_bundle.decode_video_frames(independent)
    assert all(
        np.array_equal(a, b)
        for a, b in zip(review_bundle.decode_video_frames(output), expected, strict=True)
    )


@pytest.mark.parametrize("fault", ["repeat", "near_repeat", "substitute", "local_patch"])
def test_static_mask_does_not_excuse_wrong_background(tmp_path: Path, fault: str):
    frames = []
    for index in range(COUNT):
        frame = np.full((HEIGHT, WIDTH, 3), 30 + 14 * index, np.uint8)
        frame[32:96, 48:144] = checker(0)[32:96, 48:144]
        frames.append(frame)
    source = write_source(tmp_path / "trusted.mp4", frames)
    wrong = [frame.copy() for frame in frames]
    if fault == "local_patch":
        wrong[4][4:12, 4:12] = 255
    elif fault == "substitute":
        wrong.reverse()
    else:
        wrong = [frames[0].copy() for _ in frames]
        if fault == "near_repeat":
            wrong[-1][:16, :16] += 8
    other = write_source(tmp_path / "other.mp4", wrong)
    candidate = tmp_path / "candidate.mp4"
    plan = mask_plan((48, 32, 144, 96))
    assert task(other, candidate, plan)["decoded_visual_content_validation"]["passed"]
    decoded = review_bundle.decode_video_frames(candidate)
    if fault == "near_repeat":
        assert not np.array_equal(decoded[0], decoded[-1])
    # Source pixels used for the mask are identical; only the background is wrong.
    for original, changed in zip(
        review_bundle.decode_video_frames(source),
        review_bundle.decode_video_frames(other),
        strict=True,
    ):
        assert np.array_equal(original[32:96, 48:144], changed[32:96, 48:144])
    assert all(frame[40:88, 56:136].std() < 10 for frame in decoded)
    audit = review_bundle.validate_review_clip_visual_content(
        source_video_path=source,
        output_path=candidate,
        start_frame=0,
        end_frame=COUNT - 1,
        expected_frame_count=COUNT,
        expected_fps=FPS,
        expected_width=WIDTH,
        expected_height=HEIGHT,
        role="automatic",
        regions_by_frame=plan,
        settings=SETTINGS,
        output_info=media.probe_media(candidate),
    )
    assert not audit["passed"]
    assert audit["correspondence"]["checked_frame_count"] == COUNT
    assert audit["correspondence"]["mismatch_count"] > 0


def test_textured_task_clip_preserves_audio_and_checks_absolute_frame_mapping(tmp_path: Path):
    rows, cols = np.indices((HEIGHT, WIDTH))
    frames = []
    for index in range(COUNT):
        gray = ((cols * 5 + rows * 3 + index * 19) % 224 + 16).astype(np.uint8)
        frames.append(np.dstack([gray, np.roll(gray, index * 2, axis=1), 255 - gray]))
    source = write_source(tmp_path / "source.mp4", frames, audio=True)
    plan = mask_plan((-4, 0, 125, 102))
    plan[5].append(rendering.RenderRegion(5, (60, 32, 144, 96), "overlap", "covered", {}))
    del plan[6]
    candidate = tmp_path / "task.mp4"
    audit = task(source, candidate, plan, start=2, stop=10, audio=True)
    assert audit["output_frame_count"] == 8
    assert media.probe_media(candidate).audio_stream is not None
    assert abs(audit["duration_seconds"] - 8 / FPS) < 1 / FPS
    assert audit["decoded_visual_content_validation"]["correspondence"]["start_frame"] == 2
    original = tmp_path / "original.mp4"
    review_bundle.render_review_clip_by_frames(
        source,
        original,
        2,
        9,
        fps=FPS,
        width=WIDTH,
        height=HEIGHT,
        source_has_audio=True,
        role="original",
        regions_by_frame={},
        settings=None,
        privacy_regions_path=None,
        interval_decisions_path=None,
        renderer_config=CONFIG.payload(),
        renderer_config_hash=CONFIG.stable_hash(),
        overwrite=False,
    )
    application = review_bundle.validate_rendered_region_application(
        original_clip_path=original,
        rendered_clip_path=candidate,
        source_video_path=source,
        frame_mapping=review_bundle.TaskFrameMapping(2, 9),
        regions_by_frame=plan,
        settings=SETTINGS,
        decoded_audit_dir=tmp_path / "audit",
    )
    assert application["passed"] and application["successfully_rendered_region_count"] == 8
    assert application["reference_domain"] == "source_h264_replay"
    assert application["expected_region_frames"] == [2, 3, 4, 5, 7, 8, 9]
    assert all(
        r["expected_render_mean_absdiff_inside_bbox"] == 0 for r in application["region_results"]
    )
    wrong = privacy_rendering.verify_correspondence(
        source,
        candidate,
        plan,
        settings=SETTINGS,
        expected_frame_count=8,
        start_frame=1,
        fps=FPS,
        task_clip=True,
    )
    assert not wrong["passed"] and wrong["checked_frame_count"] == 8
    full = tmp_path / "full.mp4"
    privacy_rendering.render_privacy_video(
        source,
        full,
        plan,
        settings=SETTINGS,
        width=WIDTH,
        height=HEIGHT,
        fps=FPS,
        source_has_audio=True,
        overwrite=False,
    )
    assert media.probe_media(full).audio_stream is not None
    assert privacy_rendering.verify_correspondence(
        source,
        full,
        plan,
        settings=SETTINGS,
        expected_frame_count=COUNT,
        fps=FPS,
    )["passed"]


def test_static_source_and_watermark_require_the_declared_plan(tmp_path: Path):
    source = write_source(tmp_path / "static.mp4", [checker(0)] * COUNT)
    output = tmp_path / "plain.mp4"
    audit = task(source, output, {})["decoded_visual_content_validation"]
    assert audit["all_sampled_source_frames_identical"] and audit["passed"]
    assert audit["correspondence"]["checked_frame_count"] == COUNT
    marked = rendering.RenderSettings(mode="preview", preview_watermark=True)
    preview = tmp_path / "marked.mp4"
    privacy_rendering.render_privacy_video(
        source,
        preview,
        {},
        settings=marked,
        width=WIDTH,
        height=HEIGHT,
        fps=FPS,
        source_has_audio=False,
        overwrite=False,
    )
    for policy, expected in [(marked, True), (SETTINGS, False)]:
        check = privacy_rendering.verify_correspondence(
            source,
            preview,
            {},
            settings=policy,
            expected_frame_count=COUNT,
            fps=FPS,
        )
        assert check["passed"] is expected
