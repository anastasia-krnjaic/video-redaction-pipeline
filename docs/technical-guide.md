# Technical guide

[README and movie](../README.md) · [Architecture](assets/architecture.png) · [Controlled study](study.md) · [Performance](performance.md) · [Synthetic reproduction](media.md)

The shortest way to inspect the design is to follow a missing observation from a frame to a review decision. A mask can have plausible geometry while the evidence needed to accept it is still missing. The system keeps those decisions separate from video generation.

## Implementation entry points

This distribution includes the Python processing pipeline and review server in `src/redactor/`, the React and TypeScript client in `frontend/src/`, and the [API schema](api/final_review_workspace_v1.schema.json) used by the frontend build.

| Boundary | Where to look | Responsibility |
|---|---|---|
| Source and observation | `case_pipeline.run_case_pipeline`, `detection.OpenVINOFaceADASDetector`, `plate_detection.OpenImageModelsYOLOv9S608PlateDetector` | Register the source and frame span, adapt third-party model output and preserve its origin. Synthetic inputs bypass the models. |
| Faces | `tracking.build_tracks` → `face_policy.compile_policy` → `privacy_gap_recovery.recover_privacy_gaps` | Associate observations, apply policy and evaluate remaining intervals. A review bridge can appear in a working preview without automatic acceptance. |
| Plates | `plate_tracking.track_plate_observations`, `privacy_evidence.TemporalEvidenceEngine` | Filter proposals, associate tracks and evaluate accumulated evidence. Plate interpolation has its own bounds. |
| Continuity | `scene_evidence.SceneEvidence` | For anchors L and R, check each transition ending at L+1 through R. A cut or unavailable required evidence blocks interpolation. A completed check means the heuristic detected no cut. |
| Eligibility | `privacy_records` and category adapters | Preserve observed provenance, distinguish recovered regions from proposals and issue tasks. The research automatic projection omits unaccepted geometry. |
| Media | `rendering.ordered_render_regions`, `privacy_rendering.render_privacy_video` and `verify_correspondence` | Order masks, render and replay. The regular combined preview uses media and local region checks. Latest evidence, including automatic reuse, and task clips require correspondence checks. |
| Review | `frontend/src/pages/CaseReviewPage.tsx`, `review_workspace`, `review_sessions.append_event` and `review_working_state.derive_working_state` | React manages drafts and playback. Python checks tokens and mutations, records events and derives effective state. |
| Revision | `reviewed_regions.compile_reviewed_regions` and `materialize_latest_reviewed_revision` | Bind validated media to the effective set of regions. Saving an edit and building reviewed media are separate actions. |
| Authority | `review_finalization.finalize_canonical_reviewed_case` | Check blockers, current revision, effective region digest and full-video acknowledgement. A category's `final_rendered` status alone cannot establish case approval. |

The tested reopening path is `review_finalization.reopen_case_final_for_review` in Python. It withdraws current Final authority. It is separate from the React capture. An approval for an older revision cannot authorize new reviewed media.

## Review walkthrough

These screenshots follow a separate eight-second synthetic case through the real application. Browser automation exercised the review controls for testing. No person audited the clip for privacy.

**1. Inspect Automatic and draw.** At frame 120 the checkerboard on the right is still visible. The blue rectangle defines a fixed correction through frame 159. Save is disabled.

![Automatic video with a box drawn around the right-hand checkerboard.](assets/review-01.png)

**2. Preview, then save.** The fine checks become four large tiles. Although the selector reads “Latest reviewed”, the subtitle identifies an unsaved preview. Save correction records the edit.

![Previewing unsaved correction with Save correction now enabled.](assets/review-02.png)

**3. Build and acknowledge.** Build reviewed video creates Latest reviewed. The automation played the whole revision before selecting Approve full-video review.

![Latest reviewed after the full-video acknowledgement.](assets/review-03.png)

**4. Create Final.** After checking for blockers and a matching approval, Python preserves the approved bytes. Changing the reviewed media invalidates that approval. Separate lifecycle tests reopened synthetic cases through the Python API.

![Final Results shows Final current and the same corrected checkerboard.](assets/review-04.png)

## Reproduce the independent demo

Use the shell block in the [README quick start](../README.md#quick-start) in a writable copy of the distribution. The accepted setup used Python 3.12.2, Node.js 26.0.0, npm 11.16.0 and FFmpeg and FFprobe 9.0.1. The editable install with development extras leaves inference optional. The [tested constraints](../requirements-tested.txt) narrow the declared Python ranges to the versions used on macOS arm64. They do not pin Python itself, pip, isolated build tools, system codecs or browsers. Keep the browser and one writable server on the local machine. Confirm the selected FFmpeg can actually encode the one-frame sample before building. If multiple installations exist, select the working FFmpeg and matching FFprobe on PATH. The accepted macOS setup used Homebrew. A browser that lacks H.264 decoding can load the application while failing to play the video.

The generator creates 160 frames at 20 fps and an independent review workspace in a new output directory. At 6 seconds, draw a fixed box on the right checkerboard for frames 120–159. Preview, save and build. Resolve any blockers and inspect the entire current revision before acknowledging it. Use only disposable synthetic cases for demonstration. The [capture notes](media.md) describe the automated path and byte checks.

## Run the included tests

From the project root, use the activated Python 3.12 environment and complete the [quick start](../README.md#quick-start) through the frontend build. No running server or existing review case is needed. The Python suite uses temporary synthetic files. Build first so the workspace test can exercise the production frontend.

```bash
python -m pytest -q -ra tests
npm --prefix frontend test
```

For browser checks, the [synthetic configuration](../frontend/playwright.synthetic.config.ts) selects the included synthetic specs and creates disposable workspaces. Use an installed H.264-capable Chrome for the example below. The Firefox project requires a Firefox build compatible with the locked Playwright driver. Discovery lists both projects without launching browsers.

```bash
export REDACTOR_SYNTHETIC_PYTHON="$(command -v python)"
export REDACTOR_SYNTHETIC_OUTPUT_ROOT="$(mktemp -d)"
npm --prefix frontend run test:e2e -- --config=playwright.synthetic.config.ts --list
npm --prefix frontend run test:e2e -- --config=playwright.synthetic.config.ts --project=chrome --grep "synthetic media, correction and reviewed state"
```

The last command selects one case covering navigation, a manual correction, a reviewed build and persistence without approval. Omit the project and grep options to run the included cases in both compatible browsers. Keep the explicit configuration. The bare npm script does not select the synthetic fixture or reproduce the earlier packaged-case suite. The full development validation counts in the README describe earlier runs.

## Read the experiment

The design is recorded in `scripts/temporal_protocol.json`. The study runner and category adapters are `scripts/temporal_study.py`, `temporal_face.py` and `temporal_plate.py`. With the installed project and FFmpeg tools, the runner generates new synthetic observations, truth and clips. It checks the frozen protocol digest and bound implementation files and requires a new output directory outside this tree. The [study note](study.md) summarizes the frozen results, including the limits of the F3 comparison. The [asset procedures](media.md#study-assets) read separate retained records. The aggregation step that produced the accepted effects table is outside this distribution.
