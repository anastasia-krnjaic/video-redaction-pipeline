# Where temporal processing helps

[README](../README.md) · [Comparison figure](assets/effects.png) · [Technical guide](technical-guide.md)

The largest gains came from short omissions and weak face observations. A longer gap generated useful review geometry without reducing the automatic exposure. With two nearby plates, processing sometimes **lost** coverage.

## Design and measurements

The frozen study used one six-second 320 × 180 synthetic clip per input at 30 fps. Seeds 200–209 were paired across variants within each category and scenario. The primary comparison covers 50 face inputs × four variants and 50 plate inputs × three variants. Separate stress controls stay outside these estimates. Only the evaluator used visible target truth. All observations were injected.

- **F0 and P0** retain primary observations at or above 0.30 before temporal processing and plate deduplication.
- **F1 and P1** use accepted observed evidence with interpolation disabled. Face tail prediction is also off. Association reaches 30 frames for faces and 45 for plates. Filtering, confirmation and association change together.
- **F2 and P2** permit up to nine missing frames for interpolation. F2 also permits up to three tail predictions. P2 is the full plate intervention.
- **F3** adds face policy compilation and downstream recovery. The automatic projection excludes unresolved and unaccepted geometry from the compiled preview. F2 and F3 had identical automatic plan hashes on all 50 primary face inputs.

For each visible target-frame, coverage is the share of visible target pixels in the union of expanded eligible masks. Each clip contributes its mean. A partially covered frame counts as undercovered, even with a single exposed pixel. No neural network ran. Geometric overlap cannot verify identity, visual privacy or reviewer approval.

### Median automatic coverage by variant (%)

| Scenario | F0 | F1 | F2 | F3 | P0 | P1 | P2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A · Clean | 99.888 | 99.888 | 99.888 | 99.888 | 100.000 | 100.000 | 100.000 |
| B · Short | 93.230 | 93.230 | 99.896 | 99.896 | 93.333 | 93.333 | 100.000 |
| C · Mixed | 88.229 | 88.229 | 89.896 | 89.896 | 88.333 | 88.333 | 90.000 |
| D · Crossing | 99.383 | 99.383 | 99.873 | 99.873 | 99.833 | 99.093 | 99.384 |
| E · False and weak | 93.221 | 99.888 | 99.888 | 99.888 | 93.333 | 93.333 | 93.333 |

### Median within-seed changes [Q1, Q3] in percentage points

| Scenario | Face F3 − F0 | Plate P2 − P0 |
|---|---:|---:|
| A · Clean | 0 [0, 0] | 0 [0, 0] |
| B · Short | +6.667 [+6.667, +6.667] | +6.667 [+6.667, +6.667] |
| C · Mixed | +1.667 [+1.667, +1.667] | +1.667 [+1.667, +1.667] |
| D · Crossing | +0.482 [+0.441, +0.524] | −0.385 [−0.591, +0.025] |
| E · False and weak | +6.667 [+6.667, +6.667] | 0 [0, 0] |

Each cell summarizes ten differences with linearly interpolated quartiles. For crossing plates, subtracting the two marginal medians gives about −0.450 pp using unrounded inputs. The median of the ten paired changes is −0.385 pp. These are descriptive comparisons for the specified motions and scores.

## Interpreting the results

**A and B.** Continuous observations showed no incremental gain. Even clean face observations sometimes missed an edge. With observations absent at 40–42 and 90–98, ordinary interpolation covered all 12 omitted frames per clip in both categories. Additional downstream face recovery contributed zero automatic regions.

**C.** For gaps of three and 18 frames, only 3/21 missing target-frames gained automatic coverage. On the longer interval F3 proposed 18 boxes per clip. Including those candidates geometrically would move median face coverage from 89.896% to 99.896% and add a median 124,128 excess pixel-frames. Automatic coverage during that interval stayed at zero.

**D.** The foreground target lost observations at 88–92. A neighboring mask can cover part of another target. The plate duplicate filter rejected 105 genuine proposals across ten clips. P1 fell by a paired median 0.679 pp against P0. P2 improved on P1 in every seed, by a median 0.334 pp, yet remained below P0 in seven seeds. These comparisons cannot isolate the effect of the duplicate filter alone.

**E.** Twelve true observations scored 0.25 at frames 60–71. They supported an established face track at F1, accounting for the full gain. Plates rejected them. Both trackers filtered the singleton at frame 20 but confirmed the false sequence at 110–133. Face prediction extended that sequence for three more frames, adding 0.051 pp of excess masking over F1 without a coverage benefit. Strictly missing-observation coverage is undefined for A and E.

### Masking and review burden

| Scenario | Face F3 excess % | Plate P2 excess % | F3 tasks | P1 tasks | P2 tasks |
|---|---:|---:|---:|---:|---:|
| A · Clean | 1.243 | 2.253 | 0 | 0 | 0 |
| B · Short | 1.246 | 2.251 | 0 | 20 | 0 |
| C · Mixed | 1.118 | 2.035 | 10 | 20 | 10 |
| D · Crossing | 2.344 | 4.037 | 0 | 16 | 7 |
| E · False and weak | 1.703 | 2.651 | 10 | 10 | 10 |

Excess is the median percentage of all video pixels masked outside visible targets, including safety margins. Lower excess can result from missing a target. Tasks are **totals** over ten clips per row, excluding optional and technical-only flags. F3 had 20 blockers, including ten for the rejected singleton in E. Plate blockers fell from 66 to 27. Task scopes differ by category. F0–F2 and P0 have no comparable task count. Separate visible-edge controls missed targets without a blocking task. Counts cannot estimate reviewer time or replace a full sweep.

## The predetermined movie example

[Watch C/200](assets/temporal.gif). Counts refer to 180 visible frames per category. Full, partial and zero count automatic coverage. Candidate geometry is separate. A dash means there is no comparable task contract.

| Plan | Mean % | Full | Partial | Zero | Interpolated | Candidates | Blockers |
|---|---:|---:|---:|---:|---:|---:|---:|
| F0 | 88.212 | 153 | 6 | 21 | 0 | 0 | — |
| F1 | 88.212 | 153 | 6 | 21 | 0 | 0 | — |
| F2 | 89.879 | 156 | 6 | 18 | 3 | 0 | — |
| F3 | 89.879 | 156 | 6 | 18 | 3 | 18 | 1 |
| P0 | 88.333 | 159 | 0 | 21 | 0 | 0 | — |
| P1 | 88.333 | 159 | 0 | 21 | 0 | 0 | 2 |
| P2 | 90.000 | 162 | 0 | 18 | 3 | 0 | 1 |

Only F2, F3 and P2 cover 40–42. Every variant leaves 100–117 entirely uncovered, the longest run at 18 frames or 0.60 seconds. The six partial face frames are 32, 59, 126, 164, 173 and 175. F3 has a grouped review requirement including the long gap. P1 flags both gaps separately and P2 retains the long-gap requirement. The amber overlay shows face candidates without changing either encoded comparison panel.

## What the F3 audit establishes

Across 55 native and study full-preview pairs, the ordered provenance, raw boxes and expanded mask geometry agreed. The face paths used pixelation size 16, 15% expansion, zero extra pixels and no watermark. **Twenty preview digests differed**, all in D and E. Those cases had multiple regions per frame and no candidate geometry. Their study automatic and preview digests agree.

The study serializes the ordinal at the top level. The shared path sorts the regions, nests that ordinal and leaves a default zero at the top level. This strongly supports a metadata explanation. The retained audit lacks the native ordinal stream and a digest comparison normalizing only that field. It also did not independently compare category and eligibility fields for each region. Their support comes from the face adapter, decisions and included masks. Exclusive attribution and native digest equivalence remain unproven.

Only five F3 automatic plans were encoded and replayed, covering 612 frames across A/B/C at seed 200 and the returning-cut and unavailable-evidence controls. For all five encoded cases, the native and study full-preview plans agreed in ordered geometry and provenance. Four automatic digests matched their native previews. C/200 deliberately encoded 162 of the preview's 180 regions, excluding the 18 review-only candidates. The remaining 50 comparisons, including all 20 discrepancies, have plan evidence only.
