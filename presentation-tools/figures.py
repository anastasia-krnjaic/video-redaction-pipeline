"""Draw two README figures from accepted summary tables and the reviewed architecture.

Python 3.12, Pillow 11.1.0. The reference font is the Avenir Next collection
shipped with macOS. Supply --font to locate that collection on another host.
No application imports, model inference, media reads or study execution.
"""

import argparse
import csv
import hashlib
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INPUTS = {
    "effects.csv": "92ce299a00ea552d2c2daf62e8fa37198d2bc47a77f93a0d08c26cb23cf6fdea",
    "summary.csv": "28e330d4a1746005bd13fc823cd42fd9eda262537c646b62c0d93b919f5dedb4",
}
# Manual architecture transcription, Phase 3 map SHA-256:
# 28359e79201040ebfa04d5c0eb45a9a7b12ff00d0c1480de99bd1645b1b296eb
INK, MUTED, PALE, LINE = "#112D42", "#465E72", "#F5F8FA", "#D6E2E9"
FACE, PLATE, REVIEW = "#00796C", "#235FAC", "#B45D12"
WHITE = "#FFFFFF"
FACE_BG, PLATE_BG, REVIEW_BG = "#E9F6F4", "#EDF4FC", "#FFF4E5"
STROKE = "#668297"
SCALE = 4
SCENARIOS = ("Clean", "Short gaps", "Mixed gaps", "Crossing", "False and weak")
CATEGORIES = (("face", "F3", "F0"), ("plate", "P2", "P0"))


def load_data(results):
    """Take the paired estimates from effects, cross-check them in summary."""

    def rows(name):
        path = results / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != INPUTS[name]:
            raise ValueError(f"{name} differs from the accepted inputs")
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    fields = ("category", "variant", "reference", "scenario")
    effects = {tuple(row[k] for k in fields): row for row in rows("effects.csv")}
    summary = {(*[row[k] for k in fields], row["metric"]): row for row in rows("summary.csv")}
    out = {}
    for category, variant, baseline in CATEGORIES:
        for scenario in "ABCDE":
            key = (category, variant, baseline, scenario)
            long_form = summary[(*key, "mean_coverage")]
            paired = effects[key]
            for stat in ("n", "median", "q1", "q3"):
                if paired[f"mean_coverage_{stat}"] != long_form[stat]:
                    raise ValueError(f"Paired source mismatch in {key}, {stat}")
            assert int(long_form["n"]) == 10
            out[(category, scenario)] = tuple(
                100 * float(paired[f"mean_coverage_{k}"]) for k in ("q1", "median", "q3")
            )

    def median(category, scenario, metric):
        variant = "F3" if category == "face" else "P2"
        return float(summary[category, variant, "", scenario, metric]["median"])

    short = median("face", "B", "missing_frames")
    candidates = median("face", "C", "candidate_count")
    for category, *_ in CATEGORIES:
        assert median(category, "B", "interpolation") == short
        assert median(category, "B", "missing_coverage") == 1
        assert median(category, "C", "longest_frames") == candidates
        assert median(category, "C", "recovery") == 0
    return out, int(short), int(candidates)


def pt(*coords):
    return tuple(round(v * SCALE) for v in coords)


@lru_cache(maxsize=30)
def font_for(family, size, weight):
    index = {"bold": 0, "semi": 2, "medium": 5, "book": 7}[weight]
    return ImageFont.truetype(family, round(SCALE * size), index=index)


class Canvas:
    def __init__(self, height, family):
        self.height = height
        self.family = str(family)
        self.image = Image.new("RGB", pt(850, height), WHITE)
        self.draw = ImageDraw.Draw(self.image)

    def label(self, x, y, value, size=15, weight="medium", color=INK, anchor="lm", limit=850):
        font = font_for(self.family, size, weight)
        box = self.draw.textbbox(pt(x, y), value, font=font, anchor=anchor)
        if box[0] < 0 or box[2] > self.image.width or box[2] - box[0] > limit * SCALE:
            raise ValueError(f"Text needs more space: {value} ({(box[2] - box[0]) / SCALE:g})")
        self.draw.text(pt(x, y), value, font=font, fill=color, anchor=anchor)

    def block(self, x1, y1, x2, y2, color, r=0, stroke=None):
        self.draw.rounded_rectangle(
            pt(x1, y1, x2, y2), radius=round(r * SCALE), fill=color, outline=stroke, width=SCALE
        )

    def line(self, *coords, color=LINE, width=1):
        self.draw.line(pt(*coords), fill=color, width=round(SCALE * width), joint="curve")

    def down(self, x, y1, y2):
        self.line(x, y1, x, y2 - 4, color=STROKE, width=1.75)
        self.draw.polygon(pt(x - 4.5, y2 - 6, x + 4.5, y2 - 6, x, y2), fill=STROKE)

    def right(self, x1, y, x2, both=False):
        self.line(x1 + int(both) * 4, y, x2 - 4, y, color=STROKE, width=1.75)
        self.draw.polygon(pt(x2 - 6, y - 4.5, x2 - 6, y + 4.5, x2, y), fill=STROKE)
        if both:
            self.draw.polygon(pt(x1 + 6, y - 4.5, x1 + 6, y + 4.5, x1, y), fill=STROKE)

    def save(self, target):
        final = self.image.resize((1700, self.height * 2), Image.Resampling.LANCZOS)
        final.save(target, format="PNG", optimize=True)


def signed(value):
    if value == 0:
        return "0"
    return f"{value:+.3f}".replace("-", "−")


def draw_effects(path, font, data):
    estimates, short, candidates = data
    c = Canvas(543, font)
    text = c.label
    text(28, 27, "SYNTHETIC OBSERVATIONS", 13, "bold", FACE)
    text(822, 27, "10 paired seeds per scenario", 14, "semi", MUTED, "rm")
    text(27, 61, "Change in mean automatic geometric coverage", 29, "bold")
    text(
        28,
        94,
        "Full pipeline minus primary observations. Median paired change in percentage points (pp).",
        16,
        "medium",
        MUTED,
    )

    def axis(value):
        if not -1 <= value <= 7:
            raise ValueError("The fixed plot range does not contain this value")
        return 240 + 52 * value

    for j in (1, 3):
        c.block(18, 154 + j * 56, 832, 210 + j * 56, PALE)
    c.line(18, 154, 832, 154)
    c.line(18, 434, 832, 434)
    text(28, 136, "Scenario", 14, "semi", MUTED)
    for x, color, category, delta in [(681, FACE, "Faces", "F3 − F0"), (777, PLATE, "Plates", "P2 − P0")]:
        text(x, 122, category, 15, "bold", color, "mm")
        text(x, 141, delta, 13.5, "semi", color, "mm")
    for value in range(-1, 8):
        x = axis(value)
        text(
            x,
            136,
            str(value).replace("-", "−"),
            14.5,
            "bold" if value == 0 else "medium",
            INK if value == 0 else MUTED,
            "mm",
        )
        c.line(x, 154, x, 434, color=INK if value == 0 else LINE, width=1.7 if value == 0 else 0.85)

    for i, (name, scenario) in enumerate(zip(SCENARIOS, "ABCDE", strict=True)):
        y = 182 + i * 56
        text(28, y, scenario, 13, "bold", MUTED)
        text(49, y, name, 15.5, "semi", limit=129)
        for k, (cat, color, col) in enumerate([("face", FACE, 681), ("plate", PLATE, 777)]):
            q1, median, q3 = estimates[cat, scenario]
            h = y + k * 18 - 9
            if median == 0:
                c.draw.ellipse(
                    pt(axis(0) - 4.5, h - 4.5, axis(0) + 4.5, h + 4.5),
                    fill=WHITE,
                    outline=color,
                    width=2 * SCALE,
                )
            else:
                a, b = sorted((axis(0), axis(median)))
                c.block(a, h - 5.5, b, h + 5.5, color)
            text(col, y, signed(median), 17, "bold", color, "mm")
            if abs(q3 - q1) >= 0.001:
                # The numerical quartile ranges are also printed below the plot.
                c.line(axis(q1), h, axis(q3), h, color=INK, width=1.6)
                for q in [q1, q3]:
                    c.line(axis(q), h - 7.5, axis(q), h + 7.5, color=INK, width=1.6)

    for x, cat, label, color in [(167, "face", "Faces", FACE), (424, "plate", "Plates", PLATE)]:
        q1, _, q3 = estimates[cat, "D"]
        text(x, 456, f"{label}  {signed(q1)} to {signed(q3)} pp", 14, "semi", color)
    text(28, 456, "Crossing IQR", 14, "bold")
    text(820, 456, "Other IQRs ≈ 0", 13.5, "medium", MUTED, "rm")
    c.block(18, 477, 832, 530, "#F0F5F8", 8)
    text(
        30,
        493,
        f"With short gaps, both pipelines covered all {short} omitted target-frames per clip.",
        14.5,
        "semi",
    )
    text(
        30,
        514,
        f"The {candidates}-frame face bridge in mixed gaps required review and added no automatic coverage.",
        14.5,
        "medium",
        MUTED,
    )
    c.save(path)


def draw_architecture(path, font):
    """The shared preview, proposed regions and authoritative Final have distinct roles."""
    c = Canvas(664, font)
    t = c.label
    c.block(20, 18, 830, 76, INK, 10)
    c.block(39, 34, 74, 60, INK, 4, WHITE)
    c.draw.polygon(pt(53, 40, 53, 54, 64, 47), fill=WHITE)
    t(88, 47, "Source video", 21, "bold", WHITE)
    t(810, 47, "Source hash, frame mapping and case manifest", 16, "medium", WHITE, "rm")
    c.line(425, 76, 425, 89, color=STROKE, width=1.75)
    c.line(213, 89, 637, 89, color=STROKE, width=1.75)
    for x in (213, 637):
        c.down(x, 89, 104)
    for x, color, bg, title, lines in [
        (
            20,
            FACE,
            FACE_BG,
            "Faces",
            [
                "Pretrained OpenVINO ADAS detector",
                "Track association and short interpolation",
                "Face policy and downstream gap recovery",
            ],
        ),
        (
            444,
            PLATE,
            PLATE_BG,
            "License plates",
            [
                "Pretrained OIM YOLOv9 with tiled input",
                "Track association and bounded interpolation",
                "Shared temporal evidence evaluation",
            ],
        ),
    ]:
        c.block(x, 106, x + 386, 223, bg, 9)
        t(x + 19, 128, title, 20, "bold", color)
        for i, line in enumerate(lines):
            t(x + 19, 155 + i * 23, line, 15, "medium", INK, limit=354)
        c.down(x + 193, 223, 241)

    c.block(20, 243, 830, 286, PALE, 7, LINE)
    t(39, 264, "Scene checks and eligibility", 16, "bold")
    t(808, 264, "Both paths check scene continuity before interpolation.", 15, "medium", MUTED, "rm")
    c.line(425, 286, 425, 295, color=STROKE, width=1.75)
    c.line(213, 295, 637, 295, color=STROKE, width=1.75)
    for x in (213, 637):
        c.down(x, 295, 305)
    for x, title, line1, line2, color, bg, stroke in [
        (
            20,
            "Shared renderer",
            "Render the automatic preview. Check",
            "the media and masked regions.",
            INK,
            WHITE,
            LINE,
        ),
        (
            444,
            "Review-only evidence",
            "Face bridge candidates can appear in",
            "the preview and still require review.",
            REVIEW,
            REVIEW_BG,
            None,
        ),
    ]:
        c.block(x, 307, x + 386, 393, bg, 8, stroke)
        t(x + 19, 328, title, 17.5, "bold", color)
        t(x + 19, 355, line1, 15, limit=350)
        t(x + 19, 376, line2, 15, limit=350)
    c.line(213, 393, 213, 407, 637, 407, 637, 393, color=STROKE, width=1.75)
    c.down(213, 407, 424)
    c.block(20, 426, 388, 510, WHITE, 8, LINE)
    t(39, 447, "Human review in React", 17.5, "bold")
    t(39, 472, "Inspect media, draw corrections,")
    t(39, 493, "preview changes and save decisions.")
    c.right(398, 468, 452, True)
    c.block(462, 426, 830, 510, PALE, 8, LINE)
    t(481, 447, "Python owns review state", 17.5, "bold")
    t(481, 472, "Validate changes, record events and")
    t(481, 493, "compile effective reviewed regions.")
    c.line(646, 510, 646, 527, 155, 527, color=STROKE, width=1.75)
    c.down(155, 527, 544)
    for x, w, title, line1, line2, bg, fg in [
        (
            20,
            265,
            "Latest reviewed",
            "Validate media and replay",
            "each frame from the source.",
            WHITE,
            INK,
        ),
        (
            319,
            265,
            "Revision-bound approval",
            "Resolve blockers and confirm",
            "the sweep for this revision.",
            REVIEW_BG,
            REVIEW,
        ),
        (618, 212, "Authoritative Final", "Preserve the bytes of", "the approved revision.", INK, WHITE),
    ]:
        c.block(x, 546, x + w, 645, bg, 8, LINE if bg == WHITE else None)
        t(x + 15, 570, title, 16.5, "bold", fg, limit=w - 26)
        t(x + 15, 598, line1, 14.5, color=WHITE if bg == INK else INK, limit=w - 26)
        t(x + 15, 620, line2, 14.5, color=WHITE if bg == INK else INK, limit=w - 26)
    for x in (285, 584):
        c.right(x + 6, 596, x + 28)
    c.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True, help="Accepted Phase 2 results folder")
    parser.add_argument("--output", type=Path, default=Path("docs/assets"))
    parser.add_argument("--font", type=Path, default=Path("/System/Library/Fonts/Avenir Next.ttc"))
    args = parser.parse_args()
    data = load_data(args.results)
    args.output.mkdir(parents=True, exist_ok=True)
    draw_effects(args.output / "effects.png", args.font, data)
    draw_architecture(args.output / "architecture.png", args.font)


if __name__ == "__main__":
    main()
