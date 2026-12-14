# Performance qualification

[README](../README.md) · [Architecture and validation boundaries](technical-guide.md)

The accepted qualification ran five single-pass synthetic cases in isolated workers. All 2,340 output frames passed exact source-bound replay. The following example is the 30-second 1920 × 1080 case, with 900 frames at 30 fps, one face and one plate. The inputs used compressible checker patterns and injected observations.

## Where the time went

| Stage | Seconds |
|---|---:|
| Synthetic preparation, outside total | 4.712 |
| Face tracking | 0.371 |
| Face policy and compilation, including 0.705 s of recovery | 0.821 |
| Plate tracking | 0.882 |
| Plan assembly | 0.041 |
| Render | 5.909 |
| Replay, including 5.192 s building a reference | 7.501 |
| **Measured stages, from unrounded values** | **15.524** |

The preview used the native face preview, including review bridges, and eligible plate records. Replay was an additional measured check on this preview. Rendering and replay together took 86.4% of measured time. Startup, imports, preparation, inference, audio, overlays, galleries, review packages, other validation passes, UI, human review, Latest and Final are outside the total. Instrumentation overhead is included. A single run on these patterns cannot establish end-to-end throughput.

## Memory and replay scope

Worker peak resident memory was **408.4 MiB** including preparation and imports. The largest individual child peaked at **251.7 MiB**. These peaks occurred independently. The temporary 382,200-byte reference was removed after comparison.

The scene checker caches decisions for up to 256 intervals. Overlapping intervals with different endpoints can rescan frames. Across all 58 measured scene checks, no returned OpenCV pixel arrays remained live at the end of a check. This observation excludes decoder buffers, derived copies and other allocations. It cannot bound memory across arbitrary clip lengths.

Replay checks input and plan identities, regenerates a reference in the local encoding environment and compares all decoded BGR pixels frame by frame. A match verifies correspondence to that plan under the tested profile. It cannot verify the completeness of the plan, semantic obscuration or equivalence after a different transcode.

## Environment

Apple M3, eight logical CPUs, 16 GiB RAM, macOS 26.6.2 arm64. Python 3.12.2, NumPy 2.5.5, opencv-python 4.14.0.94 with eight OpenCV threads, Click 8.5.1, Homebrew FFmpeg and FFprobe 9.0.1. BGR24 input, libx264 veryfast, CRF 23, one video thread, yuv420p, faststart and no audio. Pixelation size 16, 15% expansion, zero extra pixels and no watermark. The measurements are retained engineering evidence. No performance run was repeated for the presentation.
