"""Builds a PowerPoint summary of methods + results for this project:
myofiber-pipeline-summary.pptx in the repo root.

Pulls real numbers and real chart/overlay images already produced by the
pipeline (data/results/) -- does not fabricate or re-derive anything, just
lays out what already exists.

Usage:
  .venv/Scripts/python.exe scripts/build_presentation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.ns import qn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from myofiber_seg.config import load_config

ROOT = Path(__file__).resolve().parents[1]

# ---- palette (matches the HTML methods report) -----------------------------
PAPER   = RGBColor(0xF7, 0xF5, 0xF7)
SURFACE = RGBColor(0xFF, 0xFF, 0xFF)
INK     = RGBColor(0x21, 0x1C, 0x2E)
MUTED   = RGBColor(0x6B, 0x63, 0x7A)
HEMA    = RGBColor(0x45, 0x38, 0x68)
HEMA_SOFT = RGBColor(0xED, 0xE9, 0xF5)
EOSIN   = RGBColor(0xA8, 0x53, 0x6B)
EOSIN_SOFT = RGBColor(0xF6, 0xE9, 0xEC)
LINE    = RGBColor(0xDE, 0xD8, 0xE4)
GOOD    = RGBColor(0x2E, 0x7D, 0x5B)

HEAD_FONT = "Cambria"
BODY_FONT = "Calibri"
MONO_FONT = "Consolas"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


def new_deck() -> Presentation:
    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def blank_slide(prs):
    layout = prs.slide_layouts[6]  # blank
    slide = prs.slides.add_slide(layout)
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = PAPER
    return slide


def add_rect(slide, left, top, width, height, color, line_color=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    if line_color is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(0.75)
    shape.shadow.inherit = False
    return shape


def add_text(slide, left, top, width, height, text, *, size=18, color=INK, bold=False,
             italic=False, font=BODY_FONT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             line_spacing=1.0, letter_spacing=None, upper=False):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    run = p.add_run()
    run.text = text.upper() if upper else text
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.name = font
    f.color.rgb = color
    return box


def add_kicker(slide, text, top=Inches(0.55), left=Inches(0.7), color=EOSIN):
    return add_text(
        slide, left, top, Inches(8), Inches(0.35), text,
        size=12, color=color, bold=True, font=MONO_FONT,
    )


def add_slide_title(slide, text, top=Inches(0.88), left=Inches(0.7), width=Inches(11.9), size=30):
    return add_text(slide, left, top, width, Inches(0.9), text, size=size, color=INK, bold=True, font=HEAD_FONT)


def add_footer(slide, page_no, total):
    add_text(
        slide, Inches(0.7), Inches(7.12), Inches(6), Inches(0.3),
        "Myofiber CSA Pipeline", size=9, color=MUTED, font=MONO_FONT,
    )
    add_text(
        slide, Inches(12.0), Inches(7.12), Inches(0.7), Inches(0.3),
        f"{page_no:02d} / {total}", size=9, color=MUTED, font=MONO_FONT, align=PP_ALIGN.RIGHT,
    )


def bullets(slide, left, top, width, height, items, *, size=16, color=INK, gap=10,
            bullet_color=EOSIN, font=BODY_FONT, bold_lead=True):
    box = slide.shapes.add_textbox(left, top, width, height)
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_top = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = 1.18
        if isinstance(item, tuple):
            lead, rest = item
            r1 = p.add_run()
            r1.text = lead
            r1.font.bold = True
            r1.font.size = Pt(size)
            r1.font.name = font
            r1.font.color.rgb = color
            r2 = p.add_run()
            r2.text = rest
            r2.font.size = Pt(size)
            r2.font.name = font
            r2.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = item
            r.font.size = Pt(size)
            r.font.name = font
            r.font.color.rgb = color
    return box


def add_image_fit(slide, path, left, top, max_w, max_h, border=True):
    from PIL import Image
    w_px, h_px = Image.open(path).size
    ratio = w_px / h_px
    box_ratio = max_w / max_h
    if ratio > box_ratio:
        w = max_w
        h = Emu(int(max_w / ratio))
    else:
        h = max_h
        w = Emu(int(max_h * ratio))
    x = Emu(int(left + (max_w - w) / 2))
    y = Emu(int(top + (max_h - h) / 2))
    if border:
        pad = Emu(9525 * 2)
        add_rect(slide, Emu(x - pad), Emu(y - pad), Emu(w + pad * 2), Emu(h + pad * 2), SURFACE, LINE)
    pic = slide.shapes.add_picture(str(path), x, y, width=w, height=h)
    return pic


def stat_card(slide, left, top, width, height, label, value, detail, *, accent=False):
    add_rect(slide, left, top, width, height, SURFACE, EOSIN if accent else LINE)
    pad = Inches(0.22)
    add_text(slide, left + pad, top + Inches(0.18), width - pad * 2, Inches(0.3),
              label, size=11, color=EOSIN if accent else MUTED, bold=True, font=MONO_FONT)
    add_text(slide, left + pad, top + Inches(0.5), width - pad * 2, Inches(0.7),
              value, size=34, color=EOSIN if accent else INK, bold=True, font=HEAD_FONT)
    add_text(slide, left + pad, top + Inches(1.15), width - pad * 2, Inches(0.5),
              detail, size=12, color=MUTED, font=BODY_FONT)


def main():
    config = load_config()
    csa_cellpose = config.results_dir / "csa_cellpose"
    qc = config.results_dir / "qc"

    prs = new_deck()
    total = 12

    # ---------------- 1. Title ----------------
    s = blank_slide(prs)
    add_rect(s, 0, 0, SLIDE_W, Inches(7.5), PAPER)
    add_rect(s, 0, Inches(3.55), Inches(0.14), Inches(1.9), EOSIN)
    add_text(s, Inches(0.7), Inches(2.15), Inches(6), Inches(0.4),
              "MYOFIBER SEGMENTATION PIPELINE", size=13, color=EOSIN, bold=True, font=MONO_FONT)
    add_text(s, Inches(0.65), Inches(2.7), Inches(11.5), Inches(2.2),
              "Measuring Myofiber Cross-Sectional Area\nfrom H&E Histology",
              size=40, color=INK, bold=True, font=HEAD_FONT, line_spacing=1.08)
    add_text(s, Inches(0.7), Inches(4.75), Inches(10), Inches(0.5),
              "Methods, validation, and results", size=18, color=MUTED, font=BODY_FONT, italic=True)
    add_text(s, Inches(0.7), Inches(6.7), Inches(11), Inches(0.4),
              "178 images  ·  20 animals  ·  0.7543 µm/px  ·  Cellpose + area filter",
              size=13, color=MUTED, font=MONO_FONT)
    add_footer(s, 1, total)

    # ---------------- 2. Objective ----------------
    s = blank_slide(prs)
    add_kicker(s, "OBJECTIVE")
    add_slide_title(s, "What CSA and Feret diameter measure")
    add_text(s, Inches(0.7), Inches(1.85), Inches(11.5), Inches(1.1),
              "A myofiber is a long cylinder. Cut it perpendicular to its length and you get its true "
              "round cross-section. Cut it at an angle — or lengthwise — and area/diameter become "
              "artifacts of the cutting angle, not the fiber's real size.",
              size=17, color=INK, line_spacing=1.3)
    bullets(s, Inches(0.7), Inches(3.15), Inches(11.6), Inches(3.2), [
        ("Cross-sectional area (CSA) — ", "pixel area of the segmented fiber, converted to µm² using the 0.7543 µm/px calibration. The direct measure of fiber size."),
        ("Minimum Feret diameter — ", "the narrowest caliper width across the fiber. The standard hypertrophy/atrophy metric in muscle histology because it stays accurate even when a fiber is sliced a few degrees off-perpendicular — unlike CSA or maximum diameter, which inflate under an oblique cut."),
        ("Only cross-sectional fibers count — ", "the entire pipeline exists to find the round, perpendicular cuts and discard longitudinal or oblique ones before either measurement is made."),
    ], size=17, gap=16)
    add_footer(s, 2, total)

    # ---------------- 3. Dataset ----------------
    s = blank_slide(prs)
    add_kicker(s, "THE MATERIAL")
    add_slide_title(s, "The dataset")
    stat_card(s, Inches(0.7), Inches(1.9), Inches(2.75), Inches(1.7), "IMAGES", "178", "H&E-stained cross-sections")
    stat_card(s, Inches(3.6), Inches(1.9), Inches(2.75), Inches(1.7), "ANIMALS", "20", "each imaged separately")
    stat_card(s, Inches(6.5), Inches(1.9), Inches(2.75), Inches(1.7), "CALIBRATION", "0.7543", "µm per pixel")
    stat_card(s, Inches(9.4), Inches(1.9), Inches(3.2), Inches(1.7), "SECTIONS / ANIMAL", "2 – 13", "uneven from the start")
    add_text(s, Inches(0.7), Inches(4.05), Inches(11.6), Inches(1.4),
              "That imbalance mattered twice: once for how much real tissue was available to segment per "
              "animal, and again downstream — the final export balances every animal to the same fiber "
              "count so heavily-imaged animals can't dominate a pooled result.",
              size=16, color=INK, line_spacing=1.3)
    add_text(s, Inches(0.7), Inches(5.6), Inches(11.6), Inches(0.5),
              "File naming: <animal_id>-<section>.tif   (e.g. 892-7.tif)", size=13, color=MUTED, font=MONO_FONT)
    add_footer(s, 3, total)

    # ---------------- 4. Method development ----------------
    s = blank_slide(prs)
    add_kicker(s, "HOW THE PIPELINE WAS BUILT")
    add_slide_title(s, "Five real failures, in order")
    rows = [
        ("01", "CED filtering erased the boundary signal", "The published classical method over-smoothed this dataset's already-subtle contrast into near-noise (0.03% of pixels detected as boundary). Replaced with plain grayscale + a single mild denoise."),
        ("02", "Erosion-based seeds under-split leaky boundaries", "Real fiber boundaries have small gaps; erosion assumes a closed network. Switched to distance-transform h-maxima seeding, which also fixed internal texture creating false splits."),
        ("03", "Blood vessels fragmented into fake round “fibers”", "A vessel chopped by watershed into small round blobs passed shape filters. Fixed with a measured color rule (red−blue channel) that separates fiber sarcoplasm from vessel tissue."),
        ("04", "A max-area cutoff deleted the largest real fibers", "An early ceiling meant to reject merged blobs was also censoring genuine large fibers — the exact hypertrophy signal a study like this needs. Raised to an outlier-only bound."),
        ("05", "Watershed fabricated fibers on blank tissue", "The critical one: in any contrast-free patch, watershed still had to label every pixel. A boundary-support check — does an edge coincide with real detected boundary? — caught it."),
    ]
    top = Inches(1.85)
    row_h = Inches(1.0)
    for i, (n, head, body) in enumerate(rows):
        y = top + row_h * i
        add_text(s, Inches(0.7), y, Inches(0.6), Inches(0.4), n, size=16, color=MUTED, font=MONO_FONT)
        add_text(s, Inches(1.35), y, Inches(4.55), Inches(0.9), head, size=14.5, color=INK, bold=True, font=BODY_FONT, line_spacing=1.1)
        add_text(s, Inches(6.05), y, Inches(6.3), Inches(0.9), body, size=12.5, color=MUTED, font=BODY_FONT, line_spacing=1.15)
    add_footer(s, 4, total)

    # ---------------- 5. Method comparison numbers ----------------
    s = blank_slide(prs)
    add_kicker(s, "THE PIVOT")
    add_slide_title(s, "Classical vs. Cellpose")
    add_text(s, Inches(0.7), Inches(1.75), Inches(11.6), Inches(1.0),
              "Two independent methods, built with no shared code path, tested head-to-head rather than "
              "assuming a winner.", size=16, color=INK, line_spacing=1.3)
    stat_card(s, Inches(1.4), Inches(2.9), Inches(4.6), Inches(2.2), "CLASSICAL (THRESHOLD + WATERSHED)", "4,545", "fibers  ·  20/20 animals  ·  min 2/animal")
    stat_card(s, Inches(7.3), Inches(2.9), Inches(4.6), Inches(2.2), "CELLPOSE + AREA FILTER", "7,783", "fibers  ·  20/20 animals  ·  min 24/animal", accent=True)
    add_text(s, Inches(6.35), Inches(3.55), Inches(1.0), Inches(0.9), "→", size=32, color=EOSIN, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_text(s, Inches(1.4), Inches(5.35), Inches(10.5), Inches(1.4),
              "Both landed on the same overall CSA distribution shape — real cross-validation between two "
              "unrelated algorithms. Cellpose won on the practical measure: it recovered far more fibers on "
              "the weakest animals, raising the usable minimum from 2 fibers to 24.",
              size=15, color=MUTED, line_spacing=1.3)
    add_footer(s, 5, total)

    # ---------------- 6. Comparison chart ----------------
    s = blank_slide(prs)
    add_kicker(s, "VALIDATION")
    add_slide_title(s, "Same population shape, independently")
    add_image_fit(s, csa_cellpose / "csa_comparison_classical_vs_cellpose.png",
                  Inches(0.9), Inches(1.75), Inches(11.5), Inches(4.9))
    add_text(s, Inches(0.9), Inches(6.75), Inches(11.5), Inches(0.5),
              "Unimodal, right-skewed, peak ≈ 3,500–4,000 µm² in both — agreement that neither method is finding an artifact of its own.",
              size=13, color=MUTED, italic=True)
    add_footer(s, 6, total)

    # ---------------- 7. Cellpose failure mode ----------------
    s = blank_slide(prs)
    add_kicker(s, "WHAT CELLPOSE GETS WRONG")
    add_slide_title(s, "A safer failure mode")
    bullets(s, Inches(0.7), Inches(1.95), Inches(11.6), Inches(3), [
        ("Where contrast is real, ", "the untrained default model (cpsam_v2) segments fiber-scale objects excellently — no fine-tuning was needed."),
        ("Where contrast is weak, ", "it does not fabricate fiber-sized blobs the way the early classical pipeline did. It falls back to segmenting myonuclei — a real structure, just the wrong scale."),
        ("That's trivially fixable: ", "nuclei and fibers occupy two clearly separated size clusters (nuclei mostly < 200 µm², fibers mostly > 1,000 µm², next to nothing between). filter_fiber_scale() drops anything under 300 µm² — the middle of that measured gap."),
    ], size=17, gap=18)
    add_footer(s, 7, total)

    # ---------------- 8. Segmentation example ----------------
    s = blank_slide(prs)
    add_kicker(s, "WHAT IT LOOKS LIKE")
    add_slide_title(s, "Segmentation on a held-out image")
    add_image_fit(s, qc / "890-3_cellpose_spotcheck.png", Inches(0.7), Inches(1.75), Inches(11.9), Inches(4.9))
    add_text(s, Inches(0.7), Inches(6.75), Inches(11.6), Inches(0.5),
              "890-3.tif — not part of the original test set, checked afterward to confirm no new fabrication on unseen images.",
              size=13, color=MUTED, italic=True)
    add_footer(s, 8, total)

    # ---------------- 9. Balanced results ----------------
    s = blank_slide(prs)
    add_kicker(s, "RESULTS")
    add_slide_title(s, "Balanced fiber measurements")
    add_image_fit(s, csa_cellpose / "balanced_sanity_check.png", Inches(0.7), Inches(1.75), Inches(11.9), Inches(4.4))
    add_text(s, Inches(0.7), Inches(6.35), Inches(11.6), Inches(0.5),
              "480 fibers — 24 per animal × 20 animals — after balancing so no animal dominates the pooled distribution.",
              size=13, color=MUTED, italic=True)
    add_footer(s, 9, total)

    # ---------------- 10. Feret diameter histogram ----------------
    s = blank_slide(prs)
    add_kicker(s, "RESULTS")
    add_slide_title(s, "Minimum Feret diameter — the frequency figure")
    add_image_fit(s, csa_cellpose / "feret_min_um_histogram.png", Inches(1.4), Inches(1.7), Inches(9.0), Inches(4.5))
    add_text(s, Inches(0.7), Inches(6.35), Inches(11.6), Inches(0.6),
              "n=480   mean 67.6 µm   median 67.2 µm   std 23.0 µm   VC 340   —   5 µm bins, matching both reference papers' convention.",
              size=13, color=MUTED, font=MONO_FONT)
    add_footer(s, 10, total)

    # ---------------- 11. Limitations ----------------
    s = blank_slide(prs)
    add_kicker(s, "READ BEFORE YOU TRUST A NUMBER")
    add_slide_title(s, "Honest limitations")
    bullets(s, Inches(0.7), Inches(1.9), Inches(11.6), Inches(4.5), [
        ("Cellpose is untrained. ", "The generalist off-the-shelf model — no fine-tuning was done because the untrained result was already competitive with the tuned classical pipeline."),
        ("No formal precision/recall numbers exist yet. ", "Every quality judgment came from visual spot-checking against source tissue, not a quantified F1-score against hand-annotated ground truth."),
        ("Two animals (897, 999) are thin. ", "24 and 36 fibers respectively, from the weakest images in the dataset. The area filter alone protects them from fabrication, but it's the thinnest evidence in the dataset."),
        ("Segmentation is conservative, not exhaustive. ", "Built to miss real fibers rather than fabricate fake ones — coverage in any one image is not 100% of visible tissue, by design."),
    ], size=16, gap=16)
    add_footer(s, 11, total)

    # ---------------- 12. Closing ----------------
    s = blank_slide(prs)
    add_rect(s, 0, 0, SLIDE_W, Inches(7.5), HEMA)
    add_text(s, Inches(0.7), Inches(2.6), Inches(11.5), Inches(1.2),
              "Data and code", size=32, color=SURFACE, bold=True, font=HEAD_FONT)
    add_text(s, Inches(0.7), Inches(3.75), Inches(11.5), Inches(0.5),
              "github.com/GOPD050107/myofiber-pipeline", size=18, color=RGBColor(0xE3, 0xDD, 0xF0), font=MONO_FONT)
    add_text(s, Inches(0.7), Inches(4.5), Inches(11.5), Inches(1.2),
              "balanced_fiber_measurements.csv — 480 fibers, ready for downstream diameter/frequency analysis",
              size=15, color=RGBColor(0xC9, 0xC0, 0xDE), font=BODY_FONT)

    out_path = ROOT / "myofiber-pipeline-summary.pptx"
    prs.save(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
