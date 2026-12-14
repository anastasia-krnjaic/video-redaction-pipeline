# Media and reproduction

[README](../README.md) · [Technical guide](technical-guide.md) · [File and input hashes](../presentation-tools/provenance.json) · [Frame and timing record](../presentation-tools/temporal.json)

All footage and observations are invented. You can run the [independent synthetic demo](../README.md#quick-start) using the included code. Exact regeneration of the accepted movie and research figure requires retained study inputs that are absent from this distribution.

## Media ledger

| File | Pixels | Bytes | Frames | Caption |
|---|---:|---:|---:|---|
| [temporal.gif](assets/temporal.gif) | 1232 × 680 | 1,795,663 | 360 | C/200, faces then plates. The short gap closes. The long gap remains unmasked. |
| [architecture.png](assets/architecture.png) | 1700 × 1328 | 435,887 | 1 | Source identity, category paths, review and approval authority. |
| [effects.png](assets/effects.png) | 1700 × 1086 | 261,442 | 1 | Paired median automatic coverage changes, ten seeds per scenario. |
| [review-01.png](assets/review-01.png) | 1340 × 890 | 207,409 | 1 | Automatic with a manually drawn interval box. |
| [review-02.png](assets/review-02.png) | 1340 × 890 | 203,694 | 1 | Unsaved Preview enables Save. The selector still reads Latest reviewed. |
| [review-03.png](assets/review-03.png) | 1340 × 890 | 131,681 | 1 | Latest reviewed after Save, build, playback and automated acknowledgement. |
| [review-04.png](assets/review-04.png) | 1340 × 743 | 103,611 | 1 | Current Final after confirmation and playback. |

The stills have no playback duration. The GIF loops every **28.06 s** (14.57 s face, 13.49 s plate). Each 30 fps source and each of the four retained automatic renders has 180 frames at 320 × 180. Both six-second examples run in index order from 0 to 179. The composition scales full panels to 384 × 216 with nearest-neighbor sampling and applies a fixed GIF palette. It adds only labels, timing, timeline and the face candidate outline on the source. Neither automatic panel contains that outline.

| Source frames within each clip | Display time per frame |
|---|---:|
| Ordinary | 50 ms (20 fps, two-thirds source speed) |
| 0 and 179 | 450 and 350 ms respectively |
| 40–42 | 700 ms |
| 100–117 | 130 ms |
| 43 and 118 | 250 ms |
| Six partially covered face frames | 230 ms |

## Study assets

The [study runner](../scripts/temporal_study.py) can generate new synthetic runs. The accepted movie uses a specific C/200 index, the artifact manifest and the files listed in the [timing record](../presentation-tools/temporal.json). The figure script requires the accepted `results/summary.csv` and `results/effects.csv` before drawing either figure. **The aggregation step that produced the accepted effects table is not included.** A fresh study run alone cannot reproduce these assets exactly.

The following commands are for a holder of the retained study directory. Run from the distribution root with `PHASE2` pointing to that directory, `VENV` to the tested Python 3.12 environment and `ART_PY` to a Python 3.12.2 executable with Pillow 11.1.0. The [notices](../THIRD_PARTY_NOTICES.md) identify the separate illustration tools.

```bash
set -eu
umask 077
OUTPUT=$(mktemp -d)
PYTHONPATH="$VENV/lib/python3.12/site-packages" "$ART_PY" -B \
  presentation-tools/compose.py --study "$PHASE2" \
  --gif "$OUTPUT/temporal.gif" --record "$OUTPUT/temporal.json"
"$ART_PY" -B presentation-tools/figures.py \
  --results "$PHASE2/results" --output "$OUTPUT"
```

**Movie.** [Composer](../presentation-tools/compose.py) reads the retained artifact manifest, protocol and C/200 index. The timing record identifies every source and automatic video, frame identity file, ground truth, injected observations, region evidence, frame table and replay result by SHA-256. The composer checks the source frame hashes and decoded dimensions, binds renders to the recorded replay, and checks individual target samples, provenance and candidate status. It compares every decoded GIF frame with the planned post-quantization RGB pixels and duration. The sequence hash covers concatenated hexadecimal RGB frame hashes. The GIF is a presentation derivative. The original replay guarantee applies to the retained MP4 renders.

**Figures.** [Drawing script](../presentation-tools/figures.py) checks the accepted aggregate and paired CSV identities and agreement. The diagram transcribes the accepted engineering map. Reference fonts are the macOS Avenir Next and Menlo collections. No fonts are distributed. Library and font versions affect rasterization.

## Independent application demo and UI capture

The README demo needs no retained study records. The optional capture uses a different synthetic workspace from C/200. From the root of a writable copy, complete the [installation and locked build](../README.md#quick-start) first. Keep the virtual environment active and use installed Chrome and the tested FFmpeg tools on PATH. This command creates a fresh workspace and exercises the acknowledgement and Final controls solely for automated demonstration.

```bash
OUTPUT=$(mktemp -d)
REDACTOR_SYNTHETIC_PYTHON="$(command -v python)" node \
  presentation-tools/capture-review.cjs "$OUTPUT/review"
```

**Browser.** [Capture script](../presentation-tools/capture-review.cjs) uses the existing production build and locked Playwright installation, with Chrome and Homebrew FFmpeg on the capture host. The fixture serves a new disposable workspace over loopback. It generates 640 × 360 video at 20 fps using injected observations. The automated reviewer plays Automatic, draws the box (526, 110)–(582, 166) for source frames 120–159, previews the two-second correction, saves it, builds Latest, plays the full eight seconds and acknowledges that revision. It confirms Create Final through the UI, plays Final and checks both the revision binding and the media SHA-256.

All four native panel crops show source frame 120 at six seconds. The preview starts at that source frame. The crop excludes session chrome. No UI reconstruction, pixel retouching or manufactured approval occurred. New sessions and host rendering may change capture hashes. The provenance record lists the actual script, build, input, output and screenshot hashes and wall-clock playback observations. The application videos are generated locally and are excluded from this distribution.
