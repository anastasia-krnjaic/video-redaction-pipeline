"""Synthetic-only checks for the controlled temporal study."""

from dataclasses import replace
from itertools import product

import pytest

from redactor import plate_tracking, rendering
from scripts import temporal_face, temporal_plate
from scripts import temporal_study as study


def test_full_design_and_preselected_renders():
    categories = ("face", "plate")
    variants = {"face": ("F0", "F1", "F2", "F3"), "plate": ("P0", "P1", "P2")}
    primary = set(product(categories, "ABCDE", range(200, 210)))
    stress = set(product(categories, ("cut", "unavailable", "visible", "absent", "empty"), [0]))
    inputs = list(study.inputs())
    assert study.VARIANTS == variants
    assert len(inputs) == 110 and set(inputs) == primary | stress
    assert sum(len(variants[c]) for c, _, _ in primary) == 350
    selected = {(c, s, i) for c, s, i in inputs if study.selected(s, i)}
    assert selected == set(product(categories, "ABC", [200])) | set(
        product(categories, ("cut", "unavailable"), [0])
    )
    assert sum(len(variants[c]) for c, _, _ in selected) == 35


@pytest.mark.parametrize("category", ["face", "plate"])
def test_paired_observations_and_pixels(category):
    truth, rows = study.simulate(category, "A", 200)
    assert (truth, rows) == study.simulate(category, "A", 200)
    assert len(truth) == len(rows) == 180
    for scenario, second in [("B", range(90, 99)), ("C", range(100, 118))]:
        frames, injections = study.simulate(category, scenario, 200)
        missing = set(range(40, 43)) | set(second)
        assert {r["frame_index"] for r in injections if not r["detections"]} == missing
        for i, frame in enumerate(frames):
            assert study.pixels(frame).tobytes() == study.pixels(truth[i]).tobytes()
            assert (frame["targets"][0]["observation"] is None) == (i in missing)
            if i not in missing:
                assert injections[i] == rows[i]


def test_observations_exclude_truth_and_obey_localization_bounds():
    for category, scenario, seed in study.inputs():
        truth, rows = study.simulate(category, scenario, seed)
        for i, (frame, row) in enumerate(zip(truth, rows, strict=True)):
            assert row.keys() == {"frame_index", "detections"} and row["frame_index"] == i
            by_id = {d["candidate_id"]: d for d in row["detections"]}
            assert len(by_id) == len(row["detections"])
            for d in by_id.values():
                assert d.keys() == {
                    "candidate_id",
                    "detector_id",
                    "category",
                    "metadata",
                    "score",
                    "bbox_xyxy",
                }
                assert d["metadata"] == {"synthetic": True}
                x, y, right, bottom = d["bbox_xyxy"]
                assert 0 <= x < right <= 320 and 0 <= y < bottom <= 180
            for t in frame["targets"]:
                if t["observation"] is None:
                    continue
                observed = by_id[t["observation"]]["bbox_xyxy"]
                for axis in (0, 1):
                    left, right = t["box"][axis::2]
                    a, b = observed[axis::2]
                    assert abs((a + b - left - right) / 2) <= 3
                    assert abs((b - a) - (right - left)) <= 4


@pytest.mark.parametrize("category", ["face", "plate"])
def test_crossing_weak_false_and_primary_threshold(category):
    truth, rows = study.simulate(category, "D", 200)
    assert all(len(f["targets"]) == 2 for f in truth)
    assert [i for i, r in enumerate(rows) if len(r["detections"]) == 1] == list(range(88, 93))
    assert all(t["observation"] is not None for f in truth for t in f["targets"][1:])
    assert truth[90]["targets"][1]["occluder"] == truth[90]["targets"][0]["box"]
    truth, rows = study.simulate(category, "E", 200)
    assert all(len(f["targets"]) == 1 for f in truth)
    assert [i for i, r in enumerate(rows) if len(r["detections"]) == 2] == [20, *range(110, 134)]
    assert [i for i, r in enumerate(rows) if r["detections"][0]["score"] == 0.25] == list(
        range(60, 72)
    )
    result = study.primary(category, rows)
    assert len(result["regions"]) == 180 - 12 + 25
    assert all(r["score"] in (0.92, 0.80) and not r["candidate"] for r in result["regions"])
    assert result["tasks"] is result["blocked"] is result["flags"] is None
    row = {"frame_index": 0, "detections": [dict(rows[0]["detections"][0], score=0.30)]}
    assert len(study.primary(category, [row])["regions"]) == 1


@pytest.mark.parametrize("category", ["face", "plate"])
def test_stress_visibility_is_not_injected(category):
    present, rows = study.simulate(category, "visible", 0)
    absent, other = study.simulate(category, "absent", 0)
    assert rows == other
    assert all(f["targets"] for f in present)
    assert [f["frame"] for f in absent if f["targets"]] == list(range(4, 26))
    empty, injections = study.simulate(category, "empty", 0)
    assert not any(f["targets"] for f in empty) and not any(r["detections"] for r in injections)
    cut, rows = study.simulate(category, "cut", 0)
    continuous, other = study.simulate(category, "unavailable", 0)
    assert rows == other and [i for i, r in enumerate(rows) if not r["detections"]] == [10, 11, 12]
    assert [i for i, f in enumerate(cut) if f != continuous[i]] == [11, 12]
    assert cut[11]["targets"][0]["box"][0] == continuous[11]["targets"][0]["box"][0] + 150


def test_exact_union_occlusion_and_excess_partition():
    # Hand-specified (raw region, expanded box) pairs. The two left masks
    # cover a 5x4 union. The unrelated 4x3 mask is disjoint.
    pairs = [
        (rendering.RenderRegion(0, raw, "synthetic", "covered", {}), expanded)
        for raw, expanded in [
            ((1, 0, 3, 3), (0, 0, 4, 4)),
            ((2, 0, 4, 3), (1, 0, 5, 4)),
            ((10, 0, 12, 2), (9, 0, 13, 3)),
        ]
    ]
    front = dict(id=0, box=[0, 0, 4, 2], occluder=None, observation="a", primary=True)
    rear = dict(id=1, box=[2, 0, 8, 2], occluder=front["box"], observation=None, primary=False)
    samples, metrics = study.frame_metrics({"frame": 0, "targets": [front, rear]}, pairs, pairs)
    assert [(t["area"], t["hit"], t["raw"]) for t in samples] == [(8, 8, 0.75), (8, 2, 0)]
    assert metrics["mean_coverage"] == 0.625
    assert metrics["excess_pixels"] == 32 - 10
    assert metrics["spill_pixels"] == 3 and metrics["unrelated_raw_pixels"] == 4
    assert metrics["margin_pixels"] == 15 and metrics["negative_pixels"] == 0
    empty, negative = study.frame_metrics({"frame": 1, "targets": []}, pairs, pairs)
    assert empty == [] and negative["mean_coverage"] is None
    assert negative["negative_pixels"] == negative["excess_pixels"] == 32


def test_review_only_candidate_in_preview_but_never_automatic():
    candidate = dict(frame=0, box=[0, 0, 10, 10], candidate=True, provenance="review_bridge")
    assert study.plan([candidate]) == {}
    preview = study.ordered(study.plan([candidate], preview=True)[0])
    assert preview[0][1] == (0, 0, 12, 12)
    t = dict(id=0, box=candidate["box"], occluder=None, observation=None, primary=False)
    samples, metrics = study.frame_metrics({"frame": 0, "targets": [t]}, [], preview)
    assert samples[0]["coverage"] == 0 and samples[0]["preview"] == 1
    assert metrics["excess_pixels"] == 0 and metrics["preview_excess_pixels"] == 44


def test_longest_breaks_at_absence_and_full_coverage():
    samples = [
        dict(target=k, frame=i, area=100, hit=hit)
        for i, first in [(0, 0), (1, 95), (3, 99), (4, 100), (5, 99), (6, 99)]
        for k, hit in [(0, first), (1, 100)]
    ]
    assert study.longest(samples) == {0: 2, 1: 0}
    assert study.longest([]) == {}


def test_interventions_only_change_synthesis_budgets():
    assert study.THRESHOLD == {"face": 0.30, "plate": 0.30}
    face = temporal_face.configuration()
    assert face["association"]["max_frame_distance"] == 30
    assert face["weak_threshold"] == 0.20 and face["strong_threshold"] == 0.30
    assert face["tracking"]["F1"] == dict(max_gap_frames=0, max_tail_prediction_frames=0)
    assert (
        face["tracking"]["F2"]
        == face["tracking"]["F3"]
        == dict(max_gap_frames=9, max_tail_prediction_frames=3)
    )
    assert temporal_plate.TRACKING["P2"] == plate_tracking.default_config()
    assert temporal_plate.TRACKING["P1"] == replace(
        plate_tracking.default_config(), max_safe_interpolation_gap_seconds=0.0
    )
    assert temporal_plate.TRACKING["P2"].max_association_gap_seconds == 1.5
    assert temporal_plate.TRACKING["P2"].max_safe_interpolation_gap_seconds == 0.3


def test_paired_aggregation_uses_matching_seeds_and_only_defined_pairs():
    rows = [
        dict(category="plate", scenario="A", seed=i, variant=v, metric=m)
        for v, values in [("P0", [2, 1, 10]), ("P1", [1, 100, 9]), ("P2", [3, None, 13])]
        for i, m in enumerate(values)
    ]
    summary = {(r["variant"], r["reference"]): r for r in study.aggregate(rows[::-1], ["metric"])}
    assert summary["P1", ""]["median"] == 9
    assert summary["P1", "P0"]["median"] == -1
    paired = summary["P2", "P1"]
    assert (paired["n"], paired["median"], paired["q1"], paired["q3"]) == (2, 3, 2.5, 3.5)
    assert summary["P2", "P0"]["median"] == 2
    with pytest.raises(ValueError, match="Unpaired"):
        list(study.aggregate(rows[:-1], ["metric"]))


@pytest.mark.parametrize(("category", "variant"), [("face", "F3"), ("plate", "P2")])
def test_production_scene_and_replay_binding(tmp_path, category, variant):
    import json

    key = dict(category=category, scenario="off_grid", seed=199, variant=variant)
    truth, rows = study.simulate(category, "A", 199)
    truth, rows = truth[:24], rows[:24]
    for i in range(9, 12):
        rows[i]["detections"] = []
        truth[i]["targets"][0].update(observation=None, primary=False)
    source = study.source_file(tmp_path, truth)
    assert source == study.source_file(tmp_path, truth)
    obs = tmp_path / "input.jsonl"
    obs.write_text("".join(json.dumps(r) + "\n" for r in rows))
    adapter = temporal_face if variant == "F3" else temporal_plate
    for failure in (None, 10):
        work = tmp_path / str(failure)
        work.mkdir()
        evidence = adapter.run(variant, source, obs, work, len(rows), failure)
        eligible = study.plan(evidence["regions"])
        preview = study.plan(evidence["regions"], True)
        result, _, _ = study.score(key, truth, evidence, eligible, preview)
        assert result["strong"] == 21
        assert result["interpolation"] == (3 if failure is None else 0)
        if failure is not None:
            assert result["missing_coverage"] == 0 and result["blocking_count"] >= 1
            continue
        hashes = dict(
            source_sha256=study.media.sha256_file(source),
            plan_sha256=study.video.plan_sha256(eligible, study.SETTINGS),
        )
        if category == "plate":
            assert hashes["plan_sha256"] == evidence["eligible_plan_sha256"]
        check = study.render_check(tmp_path, key, source, eligible, len(rows), hashes)
        assert check["passed"] and check["replay"]["checked_frame_count"] == 24
        assert check["replay"]["source_sha256"] != check["replay"]["output_sha256"]
        assert check["replay"]["plan_sha256"] == hashes["plan_sha256"]


def test_empty_target_clip_has_undefined_continuity_and_coverage():
    truth, rows = study.simulate("face", "empty", 199)
    key = dict(category="face", scenario="empty", seed=199, variant="F0")
    result, _, _ = study.score(key, truth, study.primary("face", rows), {}, {})
    assert result["negative_pixels"] == result["excess_pixels"] == 0
    assert result["mean_coverage"] is result["longest_frames"] is result["under_frames"] is None
    assert result["task_count"] is result["flagged_seconds"] is None
