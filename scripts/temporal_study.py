"""Private synthetic temporal study. Run as python -m scripts.temporal_study OUT SHA256."""

import argparse
import csv
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2 as cv
import numpy as np

from redactor import detection, media, plate_detection, rendering
from redactor import privacy_rendering as video
from redactor.review_working_state import render_settings
from scripts import temporal_face, temporal_plate

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = Path(__file__).with_name("temporal_protocol.json")
W, H, FPS = 320, 180, 30.0
SETTINGS = render_settings()
VARIANTS = {"face": ("F0", "F1", "F2", "F3"), "plate": ("P0", "P1", "P2")}
THRESHOLD = {
    "face": detection.DEFAULT_ADAS_PRIMARY_THRESHOLD,
    "plate": plate_detection.DEFAULT_PRIMARY_THRESHOLD,
}
STRESS = ("cut", "unavailable", "visible", "absent", "empty")
KINDS = ("strong", "weak", "interpolation", "prediction", "recovery")


def inputs():
    for category in VARIANTS:
        for scenario in "ABCDE":
            for seed in range(200, 210):
                yield category, scenario, seed
        for scenario in STRESS:
            yield category, scenario, 0


def selected(scenario, seed):
    return (scenario in ("A", "B", "C") and seed == 200) or scenario in ("cut", "unavailable")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")


def write_table(path, rows):
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def simulate(category, scenario, seed):
    """Separate truth and observation channels. Draw the entire jitter tape before omission."""
    w, h = (32, 32) if category == "face" else (50, 20)
    rng = np.random.Generator(np.random.PCG64(seed))
    dx, dy, phase = map(int, rng.integers([-4, -4, 0], [5, 5, 90]))
    noise = rng.integers([-3, -3, -2, -2], [4, 4, 3, 3], size=(2, 180, 4))
    count = 180 if scenario not in STRESS else (36 if scenario in STRESS[:2] else 30)
    truth, rows = [], []
    for i in range(count):
        detections, targets = [], []

        def inject(box, score, slot):
            key = digest(f"{category}/{seed}/{i}/{slot}".encode())[:20]
            detections.append(
                dict(
                    candidate_id=key,
                    category="face" if category == "face" else "license_plate",
                    detector_id="synthetic_face"
                    if category == "face"
                    else plate_detection.DETECTOR_ID,
                    metadata={"synthetic": True},
                    score=score,
                    bbox_xyxy=box,
                )
            )
            return key

        edge = i < 4 or i > 25
        displaced = scenario == "cut" and i in (11, 12)
        for j in range(2 if scenario == "D" else 1):
            if scenario == "empty" or (scenario == "absent" and edge):
                continue
            if scenario in STRESS:
                x, y = 40 + round(i * 0.5) + 150 * displaced, 70
                omitted = (10 <= i <= 12) if count == 36 else edge
                a = b = u = v = 0
            else:
                x = dx + (218 - i if j else 38 + i)
                y = 61 + dy + round(10 * math.sin(math.tau * (i + phase) / 90)) + j * (h // 2)
                omitted = (
                    (scenario in ("B", "C") and 40 <= i <= 42)
                    or (scenario == "B" and 90 <= i <= 98)
                    or (scenario == "C" and 100 <= i <= 117)
                    or (scenario == "D" and not j and 88 <= i <= 92)
                )
                a, b, u, v = map(int, noise[j, i])
            score = 0.25 if scenario == "E" and 60 <= i <= 71 else 0.92
            box = [x, y, x + w, y + h]
            obs = [x + a - u, y + b - v, x + w + a + u, y + h + b + v]
            targets.append(
                dict(
                    id=j,
                    box=box,
                    occluder=targets[0]["box"] if j else None,
                    observation=None if omitted else inject(obs, score, j),
                    primary=not omitted and score >= THRESHOLD[category],
                )
            )
        if scenario == "E" and (i == 20 or 110 <= i <= 133):
            x = 250 if i == 20 else i - 45
            inject([x, 130, x + w, 130 + h], 0.80, 2)
        rows.append(dict(frame_index=i, detections=detections))
        truth.append(dict(frame=i, bright=displaced, targets=targets))
    return truth, rows


def pixels(frame):
    image = np.full((H, W, 3), 220 if frame["bright"] else 28, np.uint8)
    image[8:16, 8 : 9 + frame["frame"] % 80] = 80
    for target in reversed(frame["targets"]):
        x, y, r, b = target["box"]
        yy, xx = np.indices((b - y, r - x))
        checker = ((xx // 2 + yy // 2) % 2).astype(bool)
        if target["id"]:
            image[y:b, x:r] = np.where(checker[..., None], [220, 155, 35], [30, 62, 194])
        else:
            image[y:b, x:r] = np.where(checker[..., None], 235, 45)
    return image


def source_file(directory, truth):
    key = digest(
        json.dumps([(f["bright"], [t["box"] for t in f["targets"]]) for f in truth]).encode()
    )
    path = directory / f"{key}.mp4"
    if not path.exists():
        with video.video_pipe(path, width=W, height=H, fps=FPS, task_clip=False) as stream:
            for frame in truth:
                stream.write(pixels(frame).tobytes())
        cap = cv.VideoCapture(str(path))
        hashes = []
        try:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                hashes.append(digest(image.tobytes()))
        finally:
            cap.release()
        if len(hashes) != len(truth):
            raise ValueError("Source frame count mismatch")
        write_json(
            path.with_suffix(".json"),
            dict(sha256=media.sha256_file(path), decoded_bgr_sha256=hashes),
        )
    return path


def primary(category, rows):
    # All injected boxes are valid. No temporal gate, deduplication or candidate promotion.
    regions = [
        dict(
            frame=row["frame_index"],
            box=d["bbox_xyxy"],
            kind="strong",
            candidate=False,
            track=None,
            provenance="injected_primary",
            score=d["score"],
            candidate_id=d["candidate_id"],
            detector_id=d["detector_id"],
        )
        for row in rows
        for d in row["detections"]
        if d["score"] >= THRESHOLD[category]
    ]
    return dict(regions=regions, tracks=None, flags=None, tasks=None, blocked=None)


def plan(regions, preview=False):
    grouped = defaultdict(list)
    for r in regions:
        if preview or not r["candidate"]:
            grouped[r["frame"]].append(
                rendering.RenderRegion(r["frame"], tuple(r["box"]), r["provenance"], "covered", r)
            )
    return dict(grouped)


def ordered(regions):
    return rendering.ordered_render_regions(
        regions, frame_width=W, frame_height=H, settings=SETTINGS
    )


def rect(mask, box, value=True):
    x, y, r, b = box
    mask[y:b, x:r] = value


def union(boxes):
    out = np.zeros((H, W), bool)
    for box in boxes:
        rect(out, box)
    return out


def mean(values):
    return sum(values) / len(values) if values else None


def frame_metrics(frame, auto, preview):
    """Half-open integer rectangles. Count each background pixel just once."""
    targets = []
    required = union([])
    raw = union([r.bbox_xyxy for r, _ in auto])
    mask = union([box for _, box in auto])
    expanded_preview = union([box for _, box in preview])
    for t in frame["targets"]:
        visible = union([t["box"]])
        if t["occluder"]:
            rect(visible, t["occluder"], False)
        area = int(visible.sum())
        if not area:
            continue
        required |= visible
        hit = int((mask & visible).sum())
        targets.append(
            dict(
                frame=frame["frame"],
                target=t["id"],
                area=area,
                hit=hit,
                coverage=hit / area,
                raw=int((raw & visible).sum()) / area,
                preview=int((expanded_preview & visible).sum()) / area,
                observed=int(t["observation"] is not None),
                primary=int(t["primary"]),
            )
        )
    unrelated = union([r.bbox_xyxy for r, _ in auto if not intersects(required, r.bbox_xyxy)])
    excess = mask & ~required
    return targets, dict(
        mean_coverage=mean([t["coverage"] for t in targets]),
        preview_mean_coverage=mean([t["preview"] for t in targets]),
        excess_pixels=int(excess.sum()),
        unrelated_raw_pixels=int(unrelated.sum()),
        spill_pixels=int((excess & raw & ~unrelated).sum()),
        margin_pixels=int((excess & ~raw).sum()),
        negative_pixels=0 if targets else int(mask.sum()),
        preview_excess_pixels=int((expanded_preview & ~required).sum()),
    )


def intersects(mask, box):
    x, y, r, b = box
    return mask[y:b, x:r].any()


def longest(samples):
    """Visible target samples in time order. Absence or a covered sample ends a run."""
    last, streak, maximum = {}, {}, {}
    for t in samples:
        k, i = t["target"], t["frame"]
        previous = streak[k] if last.get(k) == i - 1 else 0
        streak[k] = previous + 1 if t["hit"] < t["area"] else 0
        maximum[k] = max(maximum.get(k, 0), streak[k])
        last[k] = i
    return maximum


def review_metrics(evidence, count):
    flags, tasks = evidence["flags"], evidence["tasks"]
    active = {i for f in flags or [] for i in range(max(0, f["start"]), min(count, f["end"] + 1))}
    workload = [t for t in tasks or [] if not t["spot"] and not t["technical_only"]]
    tracks = evidence["tracks"]
    confirmed = sum(
        t.get("render_eligible", t.get("status") == "accepted_plate_track") for t in tracks or []
    )
    return active, dict(
        flag_count=len(flags) if flags is not None else None,
        flagged_seconds=len(active) / FPS if flags is not None else None,
        task_count=len(workload) if tasks is not None else None,
        blocking_count=sum(t["blocking"] for t in workload) if tasks is not None else None,
        blocked=int(evidence["blocked"]) if evidence["blocked"] is not None else None,
        track_count=len(tracks) if tracks is not None else None,
        confirmed=confirmed if tracks is not None else None,
    )


def identities(truth, eligible):
    matched = defaultdict(list)
    for frame in truth:
        ids = {
            r.source_record["candidate_id"]: r.source_record["track"]
            for r in eligible.get(frame["frame"], [])
            if r.source_record["kind"] in ("strong", "weak")
        }
        for t in frame["targets"]:
            if t["observation"] and t["observation"] in ids:
                matched[t["id"]].append(ids[t["observation"]])
    return (
        sum(map(len, matched.values())),
        sum(a != b for tracks in matched.values() for a, b in zip(tracks, tracks[1:])),
        sum(len(set(tracks)) - 1 for tracks in matched.values()),
    )


def score(key, truth, evidence, eligible, preview):
    active, review = review_metrics(evidence, len(truth))
    samples, frames = [], []
    for i, frame in enumerate(truth):
        auto, all_regions = ordered(eligible.get(i, [])), ordered(preview.get(i, []))
        observations, measures = frame_metrics(frame, auto, all_regions)
        samples.extend(observations)
        kinds = Counter(r.source_record["kind"] for r, _ in auto)
        frames.append(
            dict(
                **key,
                frame=i,
                **measures,
                observed=sum(t["observed"] for t in observations),
                flagged=int(i in active) if evidence["flags"] is not None else None,
                candidate_count=len(all_regions) - len(auto),
                **{kind: kinds[kind] for kind in KINDS},
            )
        )
    counts = {
        field: sum(row[field] for row in frames)
        for field in (
            *KINDS,
            "candidate_count",
            "excess_pixels",
            "unrelated_raw_pixels",
            "spill_pixels",
            "margin_pixels",
            "negative_pixels",
            "preview_excess_pixels",
        )
    }
    streaks = longest(samples)
    maximum = max(streaks.values(), default=None)
    under = sum(t["hit"] < t["area"] for t in samples)
    ids = (
        identities(truth, eligible)
        if key["scenario"] == "D" and evidence["tracks"] is not None
        else (None,) * 3
    )
    result = dict(
        **key,
        frame_count=len(truth),
        target_frames=len(samples),
        observed_frames=sum(t["observed"] for t in samples),
        missing_frames=sum(not t["observed"] for t in samples),
        mean_coverage=mean([t["coverage"] for t in samples]),
        pixel_coverage=sum(t["hit"] for t in samples) / sum(t["area"] for t in samples)
        if samples
        else None,
        full_fraction=mean([t["hit"] == t["area"] for t in samples]),
        at95_fraction=mean([20 * t["hit"] >= 19 * t["area"] for t in samples]),
        missing_coverage=mean([t["coverage"] for t in samples if not t["observed"]]),
        observed_coverage=mean([t["coverage"] for t in samples if t["observed"]]),
        no_primary_coverage=mean([t["coverage"] for t in samples if not t["primary"]]),
        raw_coverage=mean([t["raw"] for t in samples]),
        preview_mean_coverage=mean([t["preview"] for t in samples]),
        under_frames=under if samples else None,
        under_seconds=under / FPS if samples else None,
        longest_frames=maximum,
        longest_seconds=maximum / FPS if samples else None,
        excess_fraction=counts["excess_pixels"] / (W * H * len(truth)),
        matched=ids[0],
        switches=ids[1],
        fragmentation=ids[2],
        **counts,
        **review,
    )
    return result, frames, dict(target_samples=samples, longest_by_target=streaks)


def aggregate(rows, metrics):
    groups = defaultdict(dict)
    for r in rows:
        group = groups[(r["category"], r["scenario"], r["variant"])]
        if r["seed"] in group:
            raise ValueError("Duplicate run")
        group[r["seed"]] = r
    for (category, scenario, variant), group in groups.items():
        variants = VARIANTS[category]
        previous = variants[: variants.index(variant)]
        for ref in dict.fromkeys(["", *previous[:1], *previous[-1:]]):
            baseline = groups[category, scenario, ref] if ref else group
            if group.keys() != baseline.keys():
                raise ValueError("Unpaired seeds")
            for metric in metrics:
                values = [
                    r[metric] - (baseline[i][metric] if ref else 0)
                    for i, r in group.items()
                    if r[metric] is not None and baseline[i][metric] is not None
                ]
                lo, mid, hi = (
                    np.quantile(values, [0.25, 0.5, 0.75], method="linear")
                    if values
                    else (None,) * 3
                )
                yield dict(
                    category=category,
                    scenario=scenario,
                    variant=variant,
                    reference=ref,
                    metric=metric,
                    n=len(values),
                    median=mid,
                    q1=lo,
                    q3=hi,
                )


def render_check(out, key, source, eligible, count, hashes):
    name = "-".join(map(str, key.values()))
    output = out / "renders" / f"{name}.mp4"
    n, m, _ = video.render_privacy_video(
        source,
        output,
        eligible,
        settings=SETTINGS,
        fps=FPS,
        width=W,
        height=H,
        source_has_audio=False,
        overwrite=False,
    )
    structure = video.validate_full_span_output(
        source,
        output,
        expected_frame_count=count,
        expected_width=W,
        expected_height=H,
        expected_fps=FPS,
        source_has_audio=False,
    )
    replay = video.verify_correspondence(
        source, output, eligible, settings=SETTINGS, expected_frame_count=count, fps=FPS
    )
    bound = (
        n == count
        and m == sum(map(len, eligible.values()))
        and replay["source_sha256"] == hashes["source_sha256"]
        and replay["plan_sha256"] == hashes["plan_sha256"]
        and replay["output_sha256"] == media.sha256_file(output)
    )
    return dict(
        **key,
        output=str(output.relative_to(out)),
        purpose="research_automatic_only",
        frame_count=n,
        regions=m,
        structure=structure,
        replay=replay,
        bound=bound,
        passed=bound and structure["passed"] and replay["passed"],
    )


def verify_protocol(expected):
    if media.sha256_file(PROTOCOL) != expected:
        raise ValueError("Study protocol changed")
    spec = json.loads(PROTOCOL.read_text())
    for name, value in spec["production_sha256"].items():
        if media.sha256_file(ROOT / name) != value:
            raise ValueError(f"Production drift: {name}")
    source = Path(__file__).read_text()
    generator = source.split("def simulate(")[1].split("def source_file(")[0]
    if digest(generator.encode()) != spec["simulation_sha256"]:
        raise ValueError("Simulation drift")
    settings = spec["settings"]
    for field, actual in (
        ("face", temporal_face.configuration()),
        ("plate", temporal_plate.configuration()),
        ("primary", THRESHOLD),
        ("applied_render_settings", asdict(SETTINGS)),
    ):
        if settings[field] != json.loads(json.dumps(actual)):
            raise ValueError(f"Configuration drift: {field}")


def run(out, protocol):
    start = time.perf_counter()
    verify_protocol(protocol)
    if out == ROOT or ROOT in out.parents:
        raise ValueError("Use an external output directory")
    results = out / "results"
    results.mkdir(parents=True)
    sources = out / "sources"
    sources.mkdir()
    records = out / "records"
    records.mkdir()
    primary_runs, stress, frames, validation = [], [], [], []
    for category, scenario, seed in inputs():
        print(category, scenario, seed, flush=True)
        truth, rows = simulate(category, scenario, seed)
        source = source_file(sources, truth)
        case = records / f"{category}-{scenario}-{seed}"
        case.mkdir()
        labels = case / "truth.json"
        write_json(labels, truth)
        obs = case / "observations.jsonl"
        obs.write_text("".join(json.dumps(r) + "\n" for r in rows))
        files = dict(source=source, truth=labels, observations=obs)
        hashes = {k + "_sha256": media.sha256_file(path) for k, path in files.items()}
        if json.loads(source.with_suffix(".json").read_text())["sha256"] != hashes["source_sha256"]:
            raise ValueError("Source substitution")
        for variant in VARIANTS[category]:
            key = dict(category=category, scenario=scenario, seed=seed, variant=variant)
            work = case / variant
            work.mkdir()
            adapter = temporal_face if category == "face" else temporal_plate
            evidence = (
                primary(category, rows)
                if variant.endswith("0")
                else adapter.run(
                    variant, source, obs, work, len(rows), 11 if scenario == "unavailable" else None
                )
            )
            if any(media.sha256_file(path) != hashes[k + "_sha256"] for k, path in files.items()):
                raise ValueError("Input drift")
            eligible = plan(evidence["regions"])
            preview = plan(evidence["regions"], preview=True)
            bound = dict(
                **hashes,
                plan_sha256=video.plan_sha256(eligible, SETTINGS),
                preview_plan_sha256=video.plan_sha256(preview, SETTINGS),
            )
            if evidence.get("eligible_plan_sha256", bound["plan_sha256"]) != bound["plan_sha256"]:
                raise ValueError("Native plan mismatch")
            row, frame_rows, details = score(key, truth, evidence, eligible, preview)
            row["primary_count"] = sum(
                d["score"] >= THRESHOLD[category] for r in rows for d in r["detections"]
            )
            row.update(bound, source=str(source.relative_to(out)))
            write_json(work / "evidence.json", dict(**row, **details, evidence=evidence))
            (stress if scenario in STRESS else primary_runs).append(row)
            frames.extend(frame_rows)
            if selected(scenario, seed):
                validation.append(render_check(out, key, source, eligible, len(rows), bound))
                write_json(results / "validation.json", validation)
    metrics = [k for k in primary_runs[0] if k not in (*key, *bound, "source")]
    write_table(results / "primary.csv", primary_runs)
    write_table(results / "stress.csv", stress)
    write_table(results / "frames.csv", frames)
    write_table(results / "summary.csv", list(aggregate(primary_runs, metrics)))
    verify_protocol(protocol)
    report = dict(
        protocol_sha256=protocol,
        primary=len(primary_runs),
        stress=len(stress),
        encodes=len(list(sources.glob("*.mp4"))),
        distinct_sources=len({r["source_sha256"] for r in primary_runs + stress}),
        rendered=len(validation),
        passed=sum(v["passed"] for v in validation),
        runtime_seconds=time.perf_counter() - start,
    )
    write_json(results / "run.json", report)
    print(report)
    if (len(primary_runs), len(stress), len(validation), report["passed"]) != (350, 35, 35, 35):
        raise ValueError("Study incomplete or validation failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("sha256")
    args = parser.parse_args()
    run(args.output.resolve(), args.sha256)
