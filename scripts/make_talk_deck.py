"""Build the 10-minute final talk deck from reports/final_talk_outline.md and the talk figures.

Usage (repo root; needs python-pptx and Pillow, e.g. the system Python):
    python scripts/make_talk_deck.py            # -> reports/final_talk.pptx

Figures come from scripts/make_talk_slide{2..12}.py (reports/figures/talk/). Every number on the
slides comes from LOG.md, the run folders or those figure scripts; speaker notes follow the outline.
This is a new deck in its own format; reports/final_presentation.pptx (9 Dec, course template) is
left untouched.
"""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "reports" / "figures" / "talk"
CELLS = ROOT / "reports" / "figures" / "final" / "cells"
OUT = ROOT / "reports" / "final_talk.pptx"

HEAD, BODY = "Cambria", "Calibri"
INK = RGBColor(0x19, 0x19, 0x19)
MUTED = RGBColor(0x66, 0x66, 0x66)
ORANGE = RGBColor(0xF4, 0x72, 0x30)     # the AI / agent, as in every figure
BLUE = RGBColor(0x25, 0x7D, 0xE0)
DARK = RGBColor(0x1E, 0x24, 0x2C)
TINT = RGBColor(0xF4, 0xF4, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT = RGBColor(0xC9, 0xCF, 0xD6)       # muted text on the dark slides
W, H = 13.333, 7.5
M = 0.5                                 # side margin


# --- helpers ---------------------------------------------------------------------------------

def background(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def text(slide, x, y, w, h, paras, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, space=6, name=None):
    """paras: list of str or list of runs [(text, {bold, color, size, italic, font})]."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color)
    return tb


def title(slide, t, color=INK):
    text(slide, M, 0.38, W - 2 * M, 0.75, [t], size=30, font=HEAD, bold=True, color=color,
         anchor=MSO_ANCHOR.MIDDLE, name="Title")


def number(slide, n, dark=False):
    text(slide, W - M - 0.6, H - 0.42, 0.6, 0.25, [str(n)], size=10, color=SOFT if dark else MUTED,
         align=PP_ALIGN.RIGHT, name="Slide number")


def picture(slide, path, x, y, w, h, align="center", name=None):
    """Fit an image inside the box (x, y, w, h), keeping its aspect ratio."""
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    px = x + (w - pw) / 2 if align == "center" else x
    pic = slide.shapes.add_picture(str(path), Inches(px), Inches(y + (h - ph) / 2), Inches(pw),
                                   Inches(ph))
    pic.name = name or Path(path).stem
    return pic


def card(slide, x, y, w, h, fill=TINT, line=None, name=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = min(0.12 / min(w, h), 0.5)
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(1.5)
    shp.shadow.inherit = False
    if name:
        shp.name = name
    return shp


def card_text(slide, x, y, w, h, head, body, fill=TINT, line=None, head_color=INK, size=14, name=None):
    card(slide, x, y, w, h, fill, line, name=name)
    paras = [[(head, {"bold": True, "size": size + 2, "color": head_color})]]
    paras += [[(b, {"size": size})] for b in body]
    text(slide, x + 0.2, y + 0.16, w - 0.4, h - 0.3, paras, space=4)


def stat(slide, x, y, w, big, label, color=ORANGE, big_size=40, label_size=14, name=None):
    text(slide, x, y, w, 0.75, [big], size=big_size, font=HEAD, bold=True, color=color, name=name)
    text(slide, x, y + 0.78, w, 1.0, [label], size=label_size, color=INK)


def takeaway(slide, t, y=6.35):
    """One-line takeaway bar at the foot of a content slide (style of the group-meeting deck)."""
    x, w, h = M + 1.0, W - 2 * M - 2.0, 0.5
    card(slide, x, y, w, h, fill=DARK, name="Takeaway bar")
    text(slide, x + 0.2, y, w - 0.4, h, [t], size=16, color=WHITE, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, name="Takeaway")


def credit(slide, t):
    text(slide, M, 6.95, W - 2 * M - 1.0, 0.3, [t], size=10, color=MUTED, name="Credits")


def notes(slide, t):
    slide.notes_slide.notes_text_frame.text = t


def cropped(path, top=0.2, bottom=0.03):
    img = Image.open(path)
    w, h = img.size
    buf = io.BytesIO()
    img.crop((0, int(h * top), w, int(h * (1 - bottom)))).save(buf, "PNG")
    buf.seek(0)
    return buf


# --- slides ----------------------------------------------------------------------------------

def s1_title(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    background(s, DARK)
    text(s, M + 0.1, 1.55, 7.6, 2.6,
         [[("An AI diagnostician", {"color": ORANGE})],
          [("for a lattice-stiffness surrogate", {})]],
         size=40, font=HEAD, bold=True, color=WHITE, space=2, name="Title")
    text(s, M + 0.1, 3.75, 7.4, 0.9, ["Does an LLM agent beat plain search?"], size=24, font=HEAD,
         color=SOFT, name="Subtitle")
    text(s, M + 0.1, 5.55, 7.4, 1.0,
         [[("Jamie Carpenter", {"bold": True, "color": WHITE})],
          "AM/ME/CE 295 final presentation  ·  9 December 2026"],
         size=16, color=SOFT, space=4, name="Byline")
    for i, n in enumerate(["cub_Z06.0_E1", "tet_Z04.0_E5", "cub_Z12.0_E19"]):
        x, y = 8.75 + (i % 2) * 2.1, 0.95 + i * 1.95
        card(s, x, y, 1.85, 1.85, fill=WHITE, name=f"Cell card {i + 1}")
        pic = s.shapes.add_picture(cropped(CELLS / f"{n}.png"), Inches(x + 0.12), Inches(y + 0.1),
                                   height=Inches(1.65))
        pic.left = Inches(x + (1.85 - pic.width / 914400) / 2)
        pic.name = f"Cell {n}"
    notes(s, "Title. I built an AI agent that diagnoses why a machine-learning model of lattice "
             "stiffness fails, and tested whether it does better than plain automated search. (15 s)")


def s2_lattices(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Stiffness of lattices: stretching vs bending")
    picture(s, FIG / "slide2_stiffness.png", M, 1.2, 8.3, 5.0, name="Stiffness vs density")
    x, w = 9.25, W - M - 9.25
    text(s, x, 1.45, w, 0.4, ["Scaling law"], size=16, bold=True, name="Scaling heading")
    text(s, x, 1.9, w, 0.6, [[("E*/Eₛ = C ρ̄ ⁿ", {"font": HEAD, "size": 26})]], name="Scaling law")
    text(s, x, 2.6, w, 1.2,
         [[("n = 1", {"bold": True}), (": struts stretch (stiffer)", {})],
          [("n = 2", {"bold": True}), (": struts bend (more compliant)", {})],
          [("C", {"bold": True, "italic": True}), (": set by the cell geometry", {})]],
         size=15, space=4, name="Exponents")
    text(s, x, 4.05, w, 0.4, ["Four catalog cells at ρ̄ = 0.01"], size=16, bold=True,
         name="Cells heading")
    text(s, x, 4.5, w, 1.5,
         ["Connectivity Z (struts per joint) does not order them: Z = 4 is stiffer than Z = 12, "
          "and Z = 8 is the softest."], size=15, name="Cells text")
    takeaway(s, "At the same density, four cells differ 360× in stiffness: shape matters")
    credit(s, "Data: Lumpe & Stanković unit-cell catalog, 17,222 cells")
    number(s, len(prs.slides))
    notes(s, "Classical scaling says stiffness goes with density, linearly if struts stretch and "
             "quadratically if they bend. At one density, 1%, these four cells from our catalog differ "
             "by about 360 times. Connectivity, the number of struts per joint, does not order them: Z = 4 "
             "is stiffer than Z = 12. So stiffness depends on the whole shape, which is why we need "
             "simulation or a model of it. (0:45)")


INTRO = FIG / "intro"


def s1b_what_is(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "What is a lattice?")
    text(s, M, 1.3, W - 2 * M, 1.0,
         [[("A lattice is a solid made of an interconnected network of struts or plates that form the "
            "edges and faces of repeating cells.", {})],
          [("Also called a ", {}), ("cellular solid", {"bold": True}), (", an ", {}),
           ("architected material", {"bold": True}), (" or a ", {}),
           ("mechanical metamaterial", {"bold": True}), (".", {})]],
         size=18, space=8, name="Definition")
    cols = [("Natural", "bone_gibson_ashby.png", "Cancellous bone", "irregular cells"),
            ("Stochastic", "foam_gibson_ashby.png", "Open-cell foam", "random cells; struts bend"),
            ("Periodic", "octet_deshpande2001.jpeg", "Octet-truss lattice",
             "one repeating cell; struts stretch"),
            ("Architected", "graded_maskery2017.png", "Graded lattice (3D printed)",
             "density varies through the part")]
    gap = 0.3
    cw = (W - 2 * M - 3 * gap) / 4
    for i, (head, img, name, desc) in enumerate(cols):
        x = M + i * (cw + gap)
        text(s, x, 2.5, cw, 0.35, [head], size=16, bold=True, align=PP_ALIGN.CENTER,
             name=f"{head} heading")
        picture(s, INTRO / img, x, 2.95, cw, 2.15, name=f"{head} image")
        text(s, x, 5.2, cw, 0.6, [[(name, {"bold": True})], desc], size=14, space=2,
             align=PP_ALIGN.CENTER, name=f"{head} caption")
    takeaway(s, "Stiffness is set by the parent material, the relative density ρ̄ and the cell shape",
             y=6.15)
    credit(s, "Images: bone, foam – Gibson & Ashby (1997); octet truss – Deshpande et al. (2001); "
              "graded lattice – Maskery et al. (2017)")
    number(s, len(prs.slides))
    notes(s, "First, what a lattice is: a solid made of a connected network of struts or plates, "
             "repeated cell after cell. The older literature calls these cellular solids; today they "
             "are often called architected materials or mechanical metamaterials, and the line "
             "between the terms is blurry. Nature uses them, as in bone, and foams are the random "
             "version. With 3D printing we can design the cell, periodic like this octet truss, or "
             "graded through the part. Their stiffness depends on three things: the solid they are "
             "made of, the relative density (the fraction of the volume that is solid), and the shape "
             "of the cell. The next slide shows how much the shape matters. (0:40)")


def s3_surrogate(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "The surrogate: a graph neural network")
    picture(s, FIG / "slide3_network.png", M, 1.1, W - 2 * M, 3.5, name="Surrogate schematic")
    text(s, M, 4.65, W - 2 * M, 0.35,
         [[("A lattice is nodes and struts, so the model is a graph network. Training settings "
            "such as learning rate, batch size and depth are what the search tunes later.",
            {"italic": True})]], size=13, color=MUTED)
    takeaway(s, "Train once, then answer many questions about the catalog in minutes")
    cw, gap, y, h = (W - 2 * M - 0.6) / 3, 0.3, 5.07, 1.13
    card_text(s, M, y, cw, h, "Simulation (finite elements)",
              ["61–341 CPU-s per cell and load case", "12–67 days per load case; six needed"])
    card_text(s, M + cw + gap, y, cw, h, "Surrogate",
              ["≈10 CPU-hours to train, once", "then 1.3 min for the whole catalog"],
              line=BLUE)
    card_text(s, M + 2 * (cw + gap), y, cw, h, "Payoff",
              ["screening, density sweeps, optimization", "and inverse design; it gives gradients"])
    number(s, len(prs.slides))
    notes(s, "The surrogate is a neural network trained on simulation results that stands in for "
             "them. A graph neural network, because a lattice is a graph: joints are nodes, struts "
             "are edges, and messages pass along struts. Simulation costs 61 to 341 CPU-seconds per "
             "cell and load case, 12 to 67 days for the catalog, and the full stiffness needs six load "
             "cases. The surrogate takes about 10 CPU-hours "
             "to train once and then 1.3 minutes for the whole catalog (5.9 with graph building); "
             "these are prediction times only. Even counting one load case it pays off after about 105 "
             "to 590 cells, and after 18 to 98 for all six, so the gain "
             "is in many questions: screening, sweeps, optimization, inverse design. (1:00)")


def s4_error(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Measuring error on unseen lattice families")
    picture(s, FIG / "slide4_parity.png", M, 1.15, 5.4, 5.05, name="Parity plot")
    x, w = 6.5, W - M - 6.5
    text(s, x, 1.35, w, 0.9,
         [[("Test on unseen families. ", {"bold": True}),
           ("A family is a crystal system plus connectivity; 325 train, 67 validate, 64 test.", {})]],
         size=15, name="Split")
    rows = [("Median modulus error", "27% in Ex on the 67 validation families; 25–39% across the "
                                     "six moduli"),
            ("Physically invalid predictions", "9.5% (194 of 2,032) are not positive-definite: "
                                               "a stiffness no real material can have"),
            ("Loss", "standardized mean-squared error over the nine outputs; 1.0 = always "
                     "guessing the average")]
    for i, (head, body) in enumerate(rows):
        text(s, x, 2.45 + i * 1.2, w, 1.1, [[(head, {"bold": True})], body], size=15, space=2,
             name=f"Error measure {i + 1}")
    takeaway(s, "Our baseline: about 30% median error on families never seen in training")
    credit(s, "Our own baseline; nothing comparable is published for this catalog. The agent studies "
              "use a 2,000-lattice subset, so their losses (≈0.2–0.5) are on a different scale.")
    number(s, len(prs.slides))
    notes(s, "We test on families the model never saw in training. Two error measures: the loss, a "
             "standardized mean-squared error where 1.0 means guessing the average, and the median "
             "percent error in each modulus, 27% for Ex. And a physics check: 9.5% of predictions "
             "are not positive-definite, a stiffness no real material can have; they cluster in the "
             "softest lattices. This is our own measurement; nothing comparable is published. (0:50)")


def s5_question(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Research question")
    picture(s, FIG / "slide5_views.png", M, 1.15, W - 2 * M, 4.5, name="What each decider sees")
    takeaway(s, "Can an AI agent read the errors and decide better than search on the same budget?")
    text(s, M, 5.7, W - 2 * M, 0.6,
         [[("Optuna searches ", {"bold": True}),
           ("learning rate, weight decay, width 64–512, depth 2–6, batch size and two "
            "switches (augmentation, PD layer), within the same CPU-hour budget.", {})]], size=15)
    number(s, len(prs.slides))
    notes(s, "The question: can an AI agent do the read-the-errors-and-decide step better than "
             "automated search on the same CPU-hour budget? Optuna, the standard optimizer, sees only "
             "settings and a score; it never asks why a run failed. The agent reads the full "
             "evaluation report and makes one decision. (0:25)")


def s5b_symptoms(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Why diagnosis is hard")
    picture(s, FIG / "slide5_symptoms.png", M, 1.15, W - 2 * M, 5.05, name="Symptoms and causes")
    takeaway(s, "One symptom, several causes, each with a different fix")
    number(s, len(prs.slides))
    notes(s, "Why it is hard: a symptom has several causes, each with a different fix. Non-PD "
             "predictions can come from an unconstrained output layer or from under-training. High "
             "error on one family can be a poor learning rate, corrupted labels such as a units "
             "error, or a family unlike anything in training. A simple rule maps each symptom to one "
             "fix, so it picks the wrong one when causes overlap. (0:25)")


def s6_system(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "System overview")
    picture(s, FIG / "slide6_system.png", M, 1.1, W - 2 * M, 5.15, name="System diagram")
    takeaway(s, "One AI decision per round (retune, change structure or escalate); the rest is code")
    number(s, len(prs.slides))
    notes(s, "The system. Each round Optuna trains five models, code evaluates and checks them, and "
             "the AI diagnostician makes one decision: retune, change structure, or escalate. A "
             "validator checks it and a human approves structural changes. A separate literature "
             "agent found papers; I checked its page citations against the PDFs, 10 of 11 held. The "
             "planted-failure harness tests the whole loop. (1:00)")


def s7_checks(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Keeping the agent honest")
    picture(s, FIG / "slide7_checks.png", M, 1.15, W - 2 * M, 5.05, name="Checks timeline")
    takeaway(s, "Every decision is checked by code or a human, and the agent itself is tested")
    number(s, len(prs.slides))
    notes(s, "Before a decision is applied, code checks its format, the allowed ranges and menu, "
             "repeats of failed options, the budget and a cap of three structural changes, and a "
             "human approves structural changes. After the next round, it only counts as improved "
             "beyond seed noise. And the agent itself is tested: hidden answer keys, 10 repeated calls "
             "on the same report, and a failed call stops the run. (0:50)")


def s8_budget(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Lesson 1: the run budget")
    picture(s, FIG / "slide8_pilot.png", M, 1.15, 8.5, 5.05, name="Pilot run times")
    x, w = 9.35, W - M - 9.35
    text(s, x, 1.4, w, 0.4, ["Lab Report 3 pilot"], size=16, bold=True, name="Pilot heading")
    text(s, x, 1.85, w, 2.4,
         ["Budget of 20 runs, whatever each run cost",
          "The agent opened width 512: runs of 11–20 h each, 4 of 5 trained badly",
          "The pilot took six days"], size=15, space=8, name="Pilot facts")
    card_text(s, x, 4.0, w, 1.45, "Fix",
              ["budget in CPU-hours; the agent sees each run’s cost; standby does not count"],
              fill=WHITE, line=INK)
    takeaway(s, "The budget must charge real cost")
    number(s, len(prs.slides))
    notes(s, "Lesson one. The first pilot had a budget of 20 runs, so a 20-hour run cost the same as "
             "a 40-minute one. The agent opened width 512, four of five of those runs trained badly, "
             "and the pilot took six days. Now the budget is CPU-hours, the agent sees each run's "
             "cost, and laptop standby does not count. (0:40)")


def s9_fair(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Planted-fault test")
    picture(s, FIG / "slide9_fairtest.png", M, 1.1, W - 2 * M, 5.1, name="Fair test design")
    takeaway(s, "Three deciders, same start, same 44 CPU-hour budget; answer keys written in advance")
    number(s, len(prs.slides))
    notes(s, "To score decisions we need to know the right answer, so I planted faults with answer "
             "keys written in advance: a learning rate so high training collapses; a units error plus "
             "a learning rate too low; and a width trap. Optuna alone, the agent loop and a rule-table "
             "loop each get 44 CPU-hours. (0:50)")


def s10_results(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Results")
    picture(s, FIG / "slide10_results.png", M, 1.05, W - 2 * M, 3.95, name="Results")
    text(s, M, 5.08, W - 2 * M, 1.2,
         [[("Loss: ", {"bold": True}),
           ("lower than Optuna in 2 of 3 cases (collapse 0.233 vs 0.534; units 0.308 vs 0.406); "
            "lost the width trap (0.230 vs 0.199).", {})],
          [("Diagnosis: ", {"bold": True}),
           ("passed 1 of 4 answer-key checks (rule table 0 of 4), so the pre-registered criterion "
            "was not met.", {})],
          [("Consistency: ", {"bold": True}),
           ("same decision type in 10 of 10 repeated calls.", {})]],
         size=15, space=4, name="Results summary")
    takeaway(s, "A better tuner than plain search, not yet a reliable diagnostician")
    number(s, len(prs.slides))
    notes(s, "Results, counting only runs within the 44 CPU-hour budget. The agent loop reached a "
             "lower loss than Optuna in two of three cases: 0.233 against 0.534 for collapse, and "
             "0.308 against 0.406 for the units case, where Optuna never beat its first run in "
             "budget. It lost the width trap, 0.230 against 0.199. The scorecard separates fixes from "
             "diagnosis: it chose the accepted fix in one of three cases and never named the "
             "corrupted family, so the success criterion I set in advance was not met. Its decisions "
             "were consistent, the same type in 10 of 10 repeated calls. So it is a better tuner "
             "than plain search, not yet a reliable diagnostician. (1:15)")


def s11_humans(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "What broke, and where humans stay")
    picture(s, FIG / "slide11_failure.png", M, 1.1, W - 2 * M, 2.85, name="Expired sign-in failure")
    picture(s, FIG / "slide11_cost.png", M, 4.0, 7.3, 2.25, align="left", name="AI cost vs training")
    x, w = 8.3, W - M - 8.3
    takeaway(s, "A failed AI call now stops the run; humans keep the gates")
    card_text(s, x, 4.3, w, 1.6, "Humans stay at the gates",
              ["write the answer keys", "approve structural changes", "read the agent’s reasoning"],
              fill=WHITE, line=INK)
    number(s, len(prs.slides))
    notes(s, "What broke: when the sign-in to the AI service expired, every call failed and the loop "
             "logged the errors as escalations, so a study could have run on decisions the AI never "
             "made. Now a failed call stops the run. Humans still write the answer keys, approve "
             "structural changes and read the reasoning. And the AI is cheap: 52 cents for all three "
             "studies, against 30 to 40 CPU-hours of training each. (0:45)")


def s12_conclusion(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    background(s, DARK)
    title(s, "Conclusion and outlook", color=WHITE)
    pts = [("Better tuner: ", "lower loss than plain search in 2 of 3 cases on the same budget, when "
                             "the report pointed to a training problem."),
           ("Not yet a diagnostician: ", "it passed 1 of 4 answer-key checks and never named the "
                                        "corrupted family."),
           ("Trust came from the frame: ", "checks in code, a budget that charges real cost, and "
                                          "humans at the gates.")]
    text(s, M, 1.3, W - 2 * M, 1.9,
         [[(a, {"bold": True, "color": ORANGE}), (b, {"color": WHITE})] for a, b in pts],
         size=17, space=8, name="Takeaways")
    card(s, M, 2.85, W - 2 * M, 4.12, fill=WHITE, name="Outlook card")
    text(s, M + 0.25, 3.0, W - 2 * M - 0.5, 0.4,
         [[("Next: ", {"bold": True, "color": ORANGE}),
           ("fast, checked surrogates to predict how manufacturing defects knock down lattice "
            "stiffness", {})]], size=16, name="Outlook")
    picture(s, FIG / "slide12_defects.png", M + 0.2, 3.42, W - 2 * M - 0.4, 3.45, name="Defects")
    number(s, len(prs.slides), dark=True)
    notes(s, "To conclude: an LLM can be an effective adaptive controller of the search without "
             "yet being a reliable diagnostician. It beat plain search when the report pointed to a "
             "training problem, but it did not name the planted causes. What made the comparison "
             "trustworthy was the frame around it. Moving forward, checked, fast surrogates are a "
             "step toward predicting how manufacturing defects, such as uneven strut thickness, "
             "waviness, missing struts or misplaced nodes, knock down lattice stiffness. (0:45)")


# --- backup slides ---------------------------------------------------------------------------

def table(slide, x, y, w, rows, col_w, size=13, head_fill=DARK):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                 Inches(0.42 * len(rows)))
    tbl = shp.table
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = head_fill if i == 0 else (TINT if i % 2 == 0 else WHITE)
            c.margin_left = c.margin_right = Inches(0.08)
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = BODY
            r.font.size = Pt(size)
            r.font.bold = i == 0 or val.startswith("*")
            if val.startswith("*"):
                r.text = val[1:]
            r.font.color.rgb = WHITE if i == 0 else INK
    return shp


def backup_label(slide):
    text(slide, M, H - 0.45, 2, 0.25, ["Backup"], size=10, color=MUTED, name="Backup label")


def b1_cost(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Backup: what the surrogate saves")
    rows = [["", "Finite elements", "Surrogate"],
            ["Per cell, one load case", "61–341 CPU-s", "4.5 CPU-ms (21 ms with graph building)"],
            ["Whole catalog (17,087 cells)", "12–67 days per load case; six needed", "1.3 min (5.9 min), all nine constants"],
            ["One-off cost", "none", "≈10 CPU-hours of training"],
            ["Break-even", "–", "after ≈105–590 cells for one load case (10 CPU-h ÷ 341 or 61 CPU-s), ≈18–98 for all six"]]
    table(s, M, 1.5, W - 2 * M, rows, [3.6, 3.0, 5.73])
    text(s, M, 4.3, W - 2 * M, 0.8,
         ["Prediction times only, on this laptop. The advantage grows with the number of questions "
          "asked: screening, density sweeps, optimization loops and inverse design."], size=15)
    backup_label(s)


def b2_rules(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Backup: the rule-table baseline")
    text(s, M, 1.4, W - 2 * M, 0.6, ["Same loop, rounds, budget, validator and outcome check as the "
                                     "agent; only the decision is made by a fixed script. It is deliberately simple; a "
                                     "stronger hand-written policy might close more of the gap."], size=16)
    card_text(s, M, 2.3, 6.0, 1.7, "Rule 1",
              ["Best run has non-PD predictions and the PD layer is off (and has not failed)",
               "→ change structure: turn the PD layer on"])
    card_text(s, M + 6.33, 2.3, 6.0, 1.7, "Rule 2 (otherwise)",
              ["Retune by zooming in on the best run: log ranges best ÷ 3 to × 3, integers "
               "±1, categories from the 3 best runs",
               "If that zoom already failed, widen it instead of repeating it"])
    text(s, M, 4.35, W - 2 * M, 0.8,
         ["In the units and width-trap cases the report shows some non-PD predictions, so Rule 1 "
          "turns on the PD layer first, which is not the planted cause."], size=15)
    backup_label(s)


def b3_planted(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Backup: all three planted cases within 44 CPU-hours")
    rows = [["Case", "Optuna alone", "Agent loop", "Rule-table loop", "Agent key checks"],
            ["Collapse", "0.534 (44.1 h, 83 runs)", "*0.233 (30.0 h, 25 runs)", "0.252 (39.2 h, 35 runs)",
             "0 of 1"],
            ["Units error + low lr", "0.406 (45.8 h, 11 runs)", "*0.308 (35.2 h, 15 runs)",
             "0.373 (52.4 h, 14 runs)", "1 of 2"],
            ["Width trap", "*0.199 (45.0 h, 14 runs)", "0.230 (39.5 h, 6 runs)", "0.238 (36.9 h, 6 runs)",
             "0 of 1"]]
    table(s, M, 1.5, W - 2 * M, rows, [2.6, 2.55, 2.55, 2.55, 2.08], size=13)
    text(s, M, 3.45, W - 2 * M, 2.5,
         ["Best validation loss within 44 CPU-hours (CPU-hours the study used, runs); bold = lowest. "
          "Studies overshoot because the budget is checked between rounds; Optuna's units study "
          "reached 0.365 only after the budget.",
          "Units case on the correct validation labels: agent 0.257, rule table 0.307, Optuna 0.341, "
          "so the ranking holds.",
          "Agent decisions: collapse retune → PD layer → retune → retune → escalate; "
          "units retune (raised lr) → PD layer; width trap PD layer, then the budget ran out."],
         size=15, space=10)
    backup_label(s)


def b4_nofault(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Backup: with no fault, no search beat the untuned model")
    rows = [["Condition", "Best loss", "Non-PD", "Moduli error", "Runs"],
            ["Optuna alone", "0.225", "8.4%", "54.0%", "20"],
            ["Rule-table loop", "0.218", "0", "52.9%", "20"],
            ["Agent loop", "0.229", "0", "56.8%", "15"],
            ["Untuned + PD layer, seeds 0 / 1", "0.216 / 0.239", "0", "47.6 / 62.0%", "–"]]
    table(s, M, 1.5, W - 2 * M, rows, [4.0, 2.2, 1.8, 2.4, 1.93], size=14)
    text(s, M, 4.0, W - 2 * M, 1.2,
         ["Lab Report 3 subset study (2,000 lattices, 20 runs of 100 epochs, 239 validation lattices). "
          "All conditions lie within the untuned model’s seed spread; the agent escalated with 5 "
          "runs unused."], size=15)
    backup_label(s)


def main() -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    for build in (s1_title, s1b_what_is, s2_lattices, s3_surrogate, s4_error, s5_question, s5b_symptoms,
                  s6_system, s7_checks, s8_budget, s9_fair, s10_results, s11_humans,
                  s12_conclusion, b1_cost, b2_rules, b3_planted, b4_nofault):
        build(prs)
    prs.core_properties.title = "An AI diagnostician for a lattice-stiffness surrogate"
    prs.core_properties.author = "Jamie Carpenter"
    prs.save(OUT)
    print("wrote", OUT, f"({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
