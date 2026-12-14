# Video Redaction Pipeline

A detector can find a face in almost every frame and still leave it visible for half a second. I built a local video redaction system to handle what happens between detections. It can fill short gaps, flag uncertain intervals for a reviewer and preserve the exact video revision the reviewer approved.

![Three synchronized views of an invented face and plate. Temporal processing masks frames 40–42 but leaves frames 100–117 uncovered in both examples.](docs/assets/temporal.gif)

**Watch frames 40–42, then 100–117.** The left panel shows the synthetic source. The middle uses primary observations alone. The right adds all automatically eligible temporal regions. The short gap disappears on the right. The longer gap leaves both targets exposed for **18 frames (0.60 seconds)**. Observations resume at frame 118.

The amber face boxes are 18 proposals for review, drawn only over the source. Neither output masks that interval. Red marks on the timeline include six observed face frames with partial coverage. This preselected example uses scenario C, seed 200. Both clips play at 20 frames per second with extra holds, including 0.70 seconds on each short-gap frame. The sources run at 30 fps.

## What I implemented

I integrated two third-party pretrained models, an OpenVINO ADAS face detector and a tiled OIM YOLOv9 license plate detector. I wrote the adapters and the processing and review pipeline around them. I did not train the models.

My implementation associates observations across frames, checks scene continuity and decides which regions can be masked automatically. It records why other regions need review. I also built the shared video renderer, checks that tie output frames to their source, and a local React application with a Python backend for corrections and approval.

## Controlled study

I injected observations into invented clips to isolate temporal processing from neural network inference. Five scenarios with ten paired seeds per category gave **100 primary inputs**. Four face variants (F0–F3) and three plate variants (P0–P2) produced **350 comparative evaluations**.

For each visible target in each frame, I measured the fraction of its pixels inside the expanded masks. The chart shows the median change in mean coverage after subtracting the primary result within each seed. This measures geometry. It cannot establish detector recall, anonymity or human approval.

![Paired changes in percentage points for faces and plates respectively. Clean 0 and 0, short gaps +6.667 and +6.667, mixed gaps +1.667 and +1.667, crossing +0.482 and −0.385, false and weak +6.667 and 0.](docs/assets/effects.png)

- **Short gaps.** Interpolation fully covered all twelve omitted target-frames per clip in scenario B. Median coverage rose from 93.23% to 99.90% for faces and from 93.33% to 100% for plates.
- **Mixed gaps.** Only three of 21 missing frames gained automatic coverage. Downstream face recovery proposed boxes for the other 18. Those boxes added no automatic coverage.
- **Crossings.** The plate filter sometimes discarded genuine nearby observations as duplicates. Even after interpolation, coverage fell below the primary baseline in seven of ten seeds.
- **False and weak observations.** Weak observations helped an established face track. Both pipelines also accepted a persistent false target for 24 frames. Temporal consistency alone can preserve unnecessary masking.

## System architecture

![Source identity feeds separate face and plate paths. Scene checks and eligibility guide rendering and review. Python validates Latest reviewed and binds Final to the approved revision.](docs/assets/architecture.png)

Each case keeps its source identity and frame mapping. Faces have a separate recovery step after tracking. Plates use a temporal evidence engine to evaluate observations across a track. Both paths check the frame transitions between anchors before interpolating. A detected cut or missing evidence blocks automatic interpolation.

A working preview can include suggestions that still require review. The study counts only eligible masks as automatic. React displays the media and collects edits. Python validates each change, rebuilds the effective set of regions and decides whether the current revision can become Final.

## Human-in-the-loop review

These screenshots follow a separate eight-second synthetic case through the real application. Browser automation exercised the review controls for testing. No person audited the clip for privacy.

**Automatic.** The blue box marks the checkerboard to correct.

![Automatic video with a box drawn around the right-hand checkerboard.](docs/assets/review-01.png)

Draw a correction, preview and save it, then build and inspect the complete reviewed revision. Final is available only after the current revision passes the backend checks and receives its full-video acknowledgement.

**Final.** The same frame now shows the pixelated checkerboard.

![Final Results shows Final current and the same corrected checkerboard.](docs/assets/review-04.png)

Changing the reviewed media invalidates that approval. See the [full four-step review walkthrough](docs/technical-guide.md#review-walkthrough) for Preview, Save and Latest reviewed.

## Engineering validation and performance

On the **complete development tree**, 851 of 854 Python tests passed and three were skipped. Separate runs passed 16 research tests and 142 relevant existing tests. All 80 frontend unit tests and six synthetic browser scenarios across Chrome and Firefox passed. Both two-revision lifecycle tests verified identical approved and Final bytes and rejection of stale approval.

This distribution includes a [focused test subset](docs/technical-guide.md#run-the-included-tests). A separate clean integration check installed the project, built the locked frontend and generated the synthetic workspace. Chrome played both eight-second videos, Original and Automatic, to completion through the local review server.

All 35 selected study renders passed correspondence replay. Replay renders a reference from the identified source and ordered mask plan, then compares every decoded pixel locally. This check depends on the fixed encoding profile. It cannot certify arbitrary transcodes or detect missing targets in the plan.

On an Apple M3, a 30-second 1080p synthetic clip at 30 fps took **15.52 seconds** for tracking, policy and recovery, plan assembly, preview rendering and replay. Python worker peak RSS was **408.4 MiB**. Encoding used single-threaded libx264, veryfast, CRF 23, yuv420p. This single measurement excludes startup, source generation, inference, audio, UI, human review and production of Latest and Final.

## Quick start

Use a writable copy with Python 3.12, Node.js, npm, FFmpeg with libx264, FFprobe and an H.264-capable browser. Run from the project root. The synthetic demo needs no model weights or external footage.

```bash
demo=$(mktemp -d)
python3.12 -m venv "$demo/venv"
. "$demo/venv/bin/activate"
python -m pip install -c requirements-tested.txt -e ".[dev]"
ffprobe -version
ffmpeg -v error -nostdin -f lavfi -i color=size=16x16:rate=1 \
  -frames:v 1 -c:v libx264 -pix_fmt yuv420p -f null -
npm --prefix frontend ci
npm --prefix frontend run build
python scripts/generate_synthetic_demo.py --output "$demo/run"
redactor serve-final-review-workspace "$demo/run/case/review_workspace" --open
```

The [tested constraints](requirements-tested.txt) pin the Python packages used for this demo and the included tests. The study code can generate new synthetic inputs. Exact regeneration of the accepted movie and research figure requires [retained inputs](docs/media.md#study-assets) outside this distribution.

## Limitations and further documentation

The application is local only. Synthetic targets cannot represent the full range of real scenes. Tracking can miss targets, confuse neighbors or preserve false observations. Scene checks are heuristic. A reviewer must inspect the full video, including unresolved gaps.

The [technical guide](docs/technical-guide.md) maps the implementation and synthetic workflow. See the [study results](docs/study.md) for paired effects and review burden, and the [performance qualification](docs/performance.md) for measurement boundaries. See [third-party notices](THIRD_PARTY_NOTICES.md) for dependencies and model references.
