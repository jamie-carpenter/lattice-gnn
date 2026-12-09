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
GREEN = RGBColor(0x00, 0xA3, 0x83)      # locked test split, as in the families figure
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
    picture(s, FIG / "slide2_stiffness.png", M - 0.1, 1.15, 9.1, 5.5, name="Stiffness vs density")
    x, w = 9.75, W - M - 9.75
    text(s, x, 1.5, w, 0.4, ["Scaling law"], size=16, bold=True, name="Scaling heading")
    text(s, x, 1.92, w, 0.6, [[("E*/Eₛ = C ρ̄ ⁿ", {"font": HEAD, "size": 26})]], name="Scaling law")
    text(s, x, 2.58, w, 0.8,
         [[("n = 1", {"bold": True}), (": struts stretch (stiffer)", {})],
          [("n = 2", {"bold": True}), (": struts bend (more compliant)", {})]],
         size=15, space=4, name="Exponents")
    text(s, x, 3.65, w, 1.6,
         [[("Connectivity Z", {"bold": True}),
           (" (struts per joint) broadly sets the mechanism: a 3D lattice needs Z ≥ 12 "
            "to be stretching-dominated.", {})]],
         size=15, name="Connectivity text")
    card(s, x, 5.1, w, 1.2, fill=DARK, name="Small takeaway")
    text(s, x + 0.18, 5.1, w - 0.36, 1.2,
         ["To understand new topologies we need data: finite-element simulation or a surrogate "
          "trained on it"], size=15, color=WHITE, anchor=MSO_ANCHOR.MIDDLE, name="Small takeaway text")
    credit(s, "Data: Lumpe & Stanković unit-cell catalog, 17,222 cells. "
              "Connectivity criterion: Deshpande, Ashby & Fleck (2001)")
    number(s, len(prs.slides))
    notes(s, "Classical scaling says stiffness goes with density, linearly if struts stretch and "
             "quadratically if they bend. Connectivity, the number of struts per joint, broadly "
             "decides which: in 3D a lattice needs a connectivity of about 12 to be "
             "stretching-dominated. But connectivity alone cannot classify every topology. At one "
             "density, 1%, these four cells from our catalog differ by about 360 times, and the "
             "order does not follow Z: cell 2 with Z = 4 is stiffer than cell 3 with Z = 12, and "
             "cell 4 with Z = 8 is the softest. Note the plot shows Ex, the stiffness along x: cells 1 "
             "and 2 sit near the stretching line only because they have struts along the loading "
             "direction; loaded in shear they would bend. The Z of 12 rule is about every load "
             "direction, and a single number like Z cannot capture strut alignment. Takeaway: "
             "connectivity sets the broad scaling, not the stiffness of every topology, so to "
             "understand new topologies we need data, from finite-element simulation or a "
             "surrogate trained on it. That is the next slide. (0:50)")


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


def small_takeaway(slide, x, y, w, h, t):
    """Small dark takeaway card in the bottom right of a content slide."""
    card(slide, x, y, w, h, fill=DARK, name="Small takeaway")
    text(slide, x + 0.18, y, w - 0.36, h, [t], size=15, color=WHITE, anchor=MSO_ANCHOR.MIDDLE,
         name="Small takeaway text")


def s3a_why_surrogate(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Why a surrogate?")
    picture(s, FIG / "slide3_cost.png", M - 0.1, 1.2, 8.2, 4.95, name="Catalog cost")
    x, w = 8.85, W - M - 8.85
    text(s, x, 1.35, w, 3.6,
         [[("Finite elements", {"bold": True}),
           (": accurate, but 61–341 CPU-s per cell and load case, timed on the simplest cells", {})],
          [("Surrogate", {"bold": True}),
           (": trained on simulation results; pays for itself after about 18–98 cells", {})],
          [("Payoff", {"bold": True}),
           (": fast predictions over a large range of topologies, for screening, density sweeps, "
            "optimization and inverse design", {})]],
         size=15, space=10, name="Cost points")
    small_takeaway(s, x, 5.0, w, 1.15,
                   "Simulate once, train once, then predict new topologies in milliseconds")
    credit(s, "FE: solid homogenization of the simplest catalog cells on a laptop. "
              "Catalog: Lumpe & Stanković (2021)")
    number(s, len(prs.slides))
    notes(s, "So why a surrogate? Finite elements are accurate but slow: 61 to 341 CPU-seconds per "
             "cell and load case, and that was for the simplest cells. For the whole catalog that is "
             "12 to 67 days per load case, and the full stiffness needs six. A surrogate is a neural "
             "network trained on simulation results that stands in for them. Ours takes about 10 "
             "CPU-hours to train once, then predicts all nine constants for the whole catalog in 1.3 "
             "minutes, about 4.5 milliseconds per cell. Counting all six load cases it pays for itself "
             "after about 18 to 98 cells. The catch is that it is approximate, which is the next part. "
             "The payoff is speed over a large range of topologies: screening, density sweeps, "
             "optimization and inverse design. (0:40)")


def s3_surrogate(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Why a graph neural network?")
    picture(s, FIG / "slide3_network.png", M, 1.1, W - 2 * M, 4.2, name="Surrogate schematic")
    x2, w2 = 8.85, W - M - 8.85
    text(s, M, 5.45, x2 - M - 0.4, 1.1,
         [[("A lattice is naturally a graph", {"bold": True}),
           (": joints are nodes, struts are edges, and connectivity defines the topology.", {})],
          [("A GNN", {"bold": True}),
           (" learns topology-dependent mechanical behavior without requiring a fixed number of "
            "joints or struts.", {})]],
         size=15, space=6, name="GNN points")
    small_takeaway(s, x2, 5.45, w2, 1.0, "One architecture for diverse lattice topologies")
    number(s, len(prs.slides))
    notes(s, "Why a graph neural network? Because a lattice is a graph: joints are nodes, struts are "
             "edges. Each layer passes messages along the struts, so after k layers a joint has seen "
             "the lattice up to k struts away. The results are pooled into one vector per lattice, "
             "and a small network predicts the nine stiffness constants. A GNN takes any topology "
             "directly, without forcing it into a fixed-size input. Training settings such as "
             "learning rate, batch size and depth are what the search tunes later. (0:35)")


def s4_error(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Measuring error on unseen lattice families")
    picture(s, FIG / "slide4_parity.png", M - 0.1, 1.15, 5.75, 5.6, name="Parity plot")
    x, w = 6.3, W - M - 6.3
    # 1. Family-based split: one line, then the three parts as small cards.
    text(s, x, 1.15, w, 0.35, ["Family-based split"], size=15, bold=True, name="Split heading")
    text(s, x, 1.47, w, 0.35,
         ["Whole families (crystal system + connectivity) are held out of training."],
         size=14, name="Split text")
    cw, gap = (w - 0.3) / 3, 0.15
    for i, (lab, n, pct, col) in enumerate([("Training", 325, "71.3%", INK),
                                            ("Validation", 67, "14.7%", BLUE),
                                            ("Locked test", 64, "14.0%", GREEN)]):
        cx = x + i * (cw + gap)
        card(s, cx, 1.9, cw, 0.66, name=f"Split card {i + 1}")
        text(s, cx + 0.12, 1.9, cw - 0.24, 0.66,
             [[(lab, {"size": 13, "color": MUTED})],
              [(f"{n}", {"bold": True, "size": 17, "color": col}),
               (f"  families · {pct}", {"size": 13})]],
             anchor=MSO_ANCHOR.MIDDLE, space=0, name=f"Split card text {i + 1}")
    # 2. The two results, side by side.
    text(s, x, 2.78, w, 0.35, ["Baseline on the validation families"], size=15, bold=True,
         name="Results heading")
    rw = (w - 0.2) / 2
    for i, (head, val, rest, sub) in enumerate([
            ("Median modulus error", "27%", " for Eₓ", "25–39% across the six moduli"),
            ("Non-positive-definite predictions", "9.5%", " (194 of 2,032)",
             "violate elastic stability")]):
        cx = x + i * (rw + 0.2)
        card(s, cx, 3.17, rw, 1.1, name=f"Result card {i + 1}")
        text(s, cx + 0.15, 3.17, rw - 0.3, 1.1,
             [[(head, {"size": 13, "color": MUTED})],
              [(val, {"bold": True, "size": 20}), (rest, {"size": 14})],
              [(sub, {"size": 13})]],
             anchor=MSO_ANCHOR.MIDDLE, space=0, name=f"Result card text {i + 1}")
    # 3. How the error is measured (the loss is defined in the notes and on the results slide).
    text(s, x, 4.45, w, 0.35, ["How the error is measured"], size=15, bold=True,
         name="Definition heading")
    picture(s, FIG / "eq_error.png", x, 4.95, w, 0.7, align="left", name="Error definition")
    small_takeaway(s, x, 6.25, w, 0.5, "Two problems to address: prediction accuracy and elastic stability")
    credit(s, "Later agent experiments use a separate 2,000-lattice subset, so their numbers are "
              "not directly comparable to this baseline.")
    number(s, len(prs.slides))
    notes(s, "How good is the surrogate? We split by family, a crystal system plus connectivity, and "
             "hold whole families out of training, so this tests new topologies rather than new "
             "copies of familiar ones: 325 families train, 67 validate, 64 are locked for the final "
             "test. On the 67 validation families the median modulus error is 27% for Ex and 25 to "
             "39% across the six moduli; it is a ratio error, so a factor of two either way counts "
             "the same. And 9.5% of predicted stiffness tensors are not positive definite, which "
             "violates elastic stability; they cluster in the softest lattices. The loss, a "
             "standardized mean-squared error where about 1 means predicting the training mean, is "
             "the number every later study minimizes. So two problems to fix: accuracy and "
             "physical validity. (0:55)")


def s5_question(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Research question")
    text(s, M, 1.22, W - 2 * M, 0.85,
         [[("Can an LLM agent diagnose model failures and improve the surrogate beyond conventional "
            "optimization, on the same CPU-hour budget?", {"font": HEAD, "size": 21})]],
         name="Question")
    picture(s, FIG / "slide5_views.png", M, 2.25, W - 2 * M, 3.9, name="What each decider sees")
    text(s, M, 6.3, 7.2, 0.6,
         [[("Controlled comparison: ", {"bold": True}),
           ("both have the same hyperparameter space, structural options and CPU-hour budget.", {})]],
         size=14, name="Fairness")
    small_takeaway(s, 8.0, 6.3, W - M - 8.0, 0.55, "The LLM steers Optuna; it does not replace it")
    number(s, len(prs.slides))
    notes(s, "Both problems on the previous slide can be attacked by changing how the GNN is trained, "
             "but which change, and why? The question: can an LLM agent diagnose why the model fails "
             "and improve it beyond conventional optimization on the same CPU-hour budget? Optuna, the "
             "standard optimizer, sees the settings of each trial and its validation loss and proposes "
             "the next configuration; it finds good settings but does not diagnose failures. In our "
             "system the agent does not replace Optuna: it reads the full evaluation, then each round "
             "makes one decision, retune Optuna's ranges, modify the model structure, or escalate to "
             "a human, and Optuna searches inside that. Both get the same search space, structural "
             "options and budget. A third decider, a fixed rule table, comes in on the planted-fault "
             "slide. (0:30)")


def s5b_symptoms(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Why diagnosis is hard")
    picture(s, FIG / "slide5_symptoms.png", M, 1.15, W - 2 * M, 5.05, name="Symptoms and causes")
    small_takeaway(s, 7.4, 6.35, W - M - 7.4, 0.5, "One symptom, several causes, each with a different fix")
    number(s, len(prs.slides))
    notes(s, "The difficulty is that an observed symptom does not uniquely identify its cause. "
             "Non-positive-definite predictions could come from an unconstrained output layer or from "
             "under-training. Enabling the PD layer, which is the rule table's default, guarantees "
             "positive definiteness by construction, but it does not fix the underlying prediction "
             "error. Similarly, high error on one family could come from poor hyperparameters, "
             "corrupted labels, or limited generalization. The interventions are the agent's three "
             "decisions from the last slide. The question is whether the agent can tell these apart "
             "and choose an appropriate intervention. (0:25)")


def s6_system(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "System overview")
    picture(s, FIG / "slide6_system.png", M, 1.1, W - 2 * M, 5.1, name="System diagram")
    small_takeaway(s, 6.4, 6.35, W - M - 6.4, 0.5,
                   "The LLM selects interventions; code executes and validates them")
    number(s, len(prs.slides))
    notes(s, "The system operates as a closed-loop research workflow. In each round, Optuna runs "
             "five training trials, and the resulting models are evaluated for prediction error and "
             "positive definiteness. Programmatic checks determine whether the previous intervention "
             "was followed by sufficient improvement and whether enough computational budget "
             "remains. The 0.02 loss drop is an empirical threshold for judging the last "
             "intervention, not a convergence or significance test. The LLM then receives the evaluation, trial history, and its previous "
             "decisions. It selects one of three actions: retune the search, modify the model "
             "structure, or escalate to a human. Every proposed intervention passes through a "
             "validator before being applied. In general a human approves structural changes and "
             "handles escalations; in these experiments structural changes were approved "
             "automatically and an escalation ended the study. Importantly, the LLM selects "
             "interventions, but code executes and evaluates them. (0:45)")


def s7_checks(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Keeping the agent honest")
    picture(s, FIG / "slide7_checks.png", M, 1.15, W - 2 * M, 5.1, name="Checks timeline")
    small_takeaway(s, 8.0, 6.45, W - M - 8.0, 0.5,
                   "The agent never grades its own performance")
    number(s, len(prs.slides))
    notes(s, "Before a decision is applied, code checks its format, that it stays inside the search "
             "limits and the structural menu, that it does not retry an option that already failed, "
             "and that there is budget for a round, with at most three structural changes. A failed "
             "API call halts the run instead of being logged as an escalation. Structural changes "
             "pass an approval gate, which was set to approve automatically in the experiments. "
             "Note that the validator checks whether a decision is admissible, not whether the "
             "agent's scientific reasoning is correct. After the next round, an intervention only "
             "counts as an improvement if the loss drops by more than 0.02, an empirical threshold "
             "from the seed-to-seed spread, or the non-PD rate drops by more than 4 percentage "
             "points; otherwise the option is marked failed. Diagnosis is evaluated separately: "
             "planted faults are scored in code against answer keys the agent never sees, and 10 "
             "repeated calls on each of six cases never changed the decision type, though the "
             "numerical bounds varied. Consistency is not correctness, which matters for the "
             "results. (0:55)")


def s8_budget(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Lesson 1: the run budget")
    picture(s, FIG / "slide8_pilot.png", M - 0.1, 1.2, 8.6, 5.0, name="Pilot run times")
    x, w = 9.25, W - M - 9.25
    text(s, x, 1.3, w, 0.4, ["Initial agent-guided study"], size=18, bold=True, font=HEAD,
         name="Pilot heading")
    text(s, x, 1.8, w, 1.7,
         [[("Problem: ", {"bold": True}),
           ("every trial cost one budget unit, regardless of model size or training time", {})],
          [("Observed: ", {"bold": True}),
           ("the agent enabled width 512; four of five width‑512 runs performed poorly", {})]],
         size=15, space=8, name="Pilot facts")
    hw = (w - 0.15) / 2
    for i, (big, small) in enumerate([("146 h", "total elapsed time"),
                                      ("71 h · 49%", "on poorly performing runs")]):
        card(s, x + i * (hw + 0.15), 3.55, hw, 0.85, name="Pilot number")
        text(s, x + i * (hw + 0.15) + 0.1, 3.58, hw - 0.2, 0.8,
             [[(big, {"bold": True, "size": 20})], [(small, {"size": 13, "color": MUTED})]],
             space=0, anchor=MSO_ANCHOR.MIDDLE, name="Pilot number text")
    card_text(s, x, 4.6, w, 1.35, "Fix",
              ["Budget in CPU-hours; report each trial’s cost to the agent; exclude laptop standby"],
              fill=WHITE, line=INK, size=14)
    small_takeaway(s, 7.9, 6.35, W - M - 7.9, 0.5, "Budget computational effort, not trial count")
    credit(s, "Initial agent-guided study, 5–11 Nov. Wall-clock hours including laptop standby pauses; the "
              "study did not record CPU-hours. Poor = validation loss > 0.2 (others ≈ 0.1).")
    number(s, len(prs.slides))
    notes(s, "Initially, the agent was given a budget based on the number of training trials, so a "
             "20-hour run consumed the same budget as a 40-minute run. When the agent expanded the "
             "search to width 512, four of those five expensive trials performed poorly, with a "
             "validation loss above 0.2. Nearly half of the recorded elapsed time, 71 of 146 hours, "
             "went to poorly performing runs. These are wall-clock hours including laptop standby, "
             "because the pilot did not record CPU-hours. This motivated switching to a CPU-hour "
             "budget and giving the agent the computational cost of each trial. (0:35)")


def s9_fair(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Planted-fault test")
    picture(s, FIG / "slide9_fairtest.png", M, 1.15, W - 2 * M, 5.1, name="Fair test design")
    small_takeaway(s, 7.0, 6.4, W - M - 7.0, 0.5,
                   "Same start, same budget; answer keys fixed before any run")
    number(s, len(prs.slides))
    notes(s, "To score diagnosis we need to know the right answer, so I planted faults with answer "
             "keys written before any run and checked only by code. Collapse: a learning-rate range "
             "so high that training collapses to the mean. Units error plus low learning rate: one "
             "family's moduli scaled by ten and a learning rate too low to train well. Width trap: "
             "widths and learning rates where width 512 failed in the initial study. Three deciders "
             "start from the same ranges with the same 44 CPU-hour budget: Optuna alone; the agent "
             "loop; and a rule-table loop, where a fixed if-then table, for example 'non-PD "
             "predictions, so turn on the PD layer', replaces the LLM. (0:50)")


def s10_results(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Results")
    picture(s, FIG / "slide10_results.png", M - 0.1, 1.1, W - 2 * M + 0.2, 5.25, name="Results")
    small_takeaway(s, 6.4, 6.45, W - M - 6.4, 0.5,
                   "Improved optimization in two of three cases, but unreliable diagnosis")
    number(s, len(prs.slides))
    notes(s, "Results, counting only runs within the 44 CPU-hour budget. The agent loop reached a "
             "lower loss than Optuna in two of three cases: 0.233 against 0.534 for collapse, and "
             "0.308 against 0.406 for the units case. It lost the width trap, 0.230 against 0.199. "
             "Against the rule table, the fairer comparison for the value of LLM reasoning, it was "
             "ahead by more than the 0.02 seed-to-seed spread only in the units case; in collapse "
             "and the width trap the difference is within noise. Each curve is a single study, so "
             "these are not statistically established differences. On diagnosis, the agent passed "
             "one of four answer-key checks and the rule table none, so the success criterion I set "
             "in advance was not met. Its decisions were consistent, the same type in 10 of 10 "
             "repeated calls, but consistency is not correctness. (1:05)")


def s11_humans(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "What broke, and where humans stay")
    picture(s, FIG / "slide11_failure.png", M, 1.2, W - 2 * M, 2.45, name="Expired sign-in failure")
    picture(s, FIG / "slide11_cost.png", M - 0.1, 3.95, 7.6, 2.5, align="left",
            name="AI cost vs training")
    x, w = 8.3, W - M - 8.3
    card_text(s, x, 4.0, w, 1.75, "Humans stay at the gates",
              ["write the answer keys", "approve structural changes", "read the agent’s reasoning"],
              fill=WHITE, line=INK, size=15)
    small_takeaway(s, 7.9, 6.4, W - M - 7.9, 0.5, "Failures stop the run; humans keep the gates")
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
    split = 6.55                                     # left edge of the outlook card
    lw = split - M - 0.35
    text(s, M, 1.35, lw, 0.45, ["Conclusions"], size=22, color=WHITE, font=HEAD, bold=True,
         name="Conclusions heading")
    pts = [("Limited optimization benefit", "Lower loss than Optuna in 2 of 3 cases; beat the rule "
                                            "table beyond the 0.02 threshold in only 1 of 3."),
           ("Unreliable diagnosis", "Only 1 of 4 answer-key checks passed; the pre-registered "
                                    "success criterion was not met."),
           ("No established advantage", "The results do not establish a consistent advantage for "
                                        "the LLM over simpler alternatives.")]
    for i, (a, b) in enumerate(pts):
        text(s, M, 2.0 + 1.28 * i, lw, 1.2,
             [[(a, {"bold": True, "color": ORANGE})], [(b, {"color": WHITE})]],
             size=17, space=3, name=f"Takeaway {i + 1}")
    text(s, M, 5.95, lw, 0.8,
         [[("Limitations: ", {"bold": True}),
           ("one study per condition, a limited intervention menu, and the locked test families "
            "were never evaluated.", {})]], size=14, color=RGBColor(0xA9, 0xB1, 0xBB), name="Limitations")
    cw = W - M - split
    card(s, split, 1.3, cw, 5.67, fill=WHITE, name="Outlook card")
    text(s, split + 0.3, 1.42, cw - 0.6, 0.45, ["Future research"], size=22, color=ORANGE, font=HEAD,
         bold=True, name="Outlook heading")
    text(s, split + 0.3, 1.9, cw - 0.6, 0.6,
         ["Extend the surrogate beyond infinite periodic lattices to include manufacturing defects "
          "and finite-size effects."], size=15, name="Outlook")
    picture(s, FIG / "slide12_defects_grid.png", split + 0.2, 2.6, cw - 0.4, 4.27, name="Defects")
    number(s, len(prs.slides), dark=True)
    notes(s, "To conclude: on the same budget the agent reached lower validation loss than Optuna "
             "in two of three cases, but beat the rule table by more than the 0.02 threshold in only "
             "one, and it passed one of four answer-key checks, so the pre-registered criterion was "
             "not met. These results rest on one study per condition, a small menu of interventions, "
             "and test families that were never evaluated. Overall, the LLM demonstrated some ability "
             "to guide optimization, but it did not reliably diagnose failures or establish a "
             "consistent advantage over simpler alternatives. The GNN surrogate itself remains a "
             "promising research direction. Currently, it predicts the homogenized stiffness of "
             "ideal, infinitely periodic lattices. Moving forward, I would like to extend this "
             "framework to account for manufacturing defects and finite-size effects, including the "
             "boundary conditions of a finite specimen, ultimately predicting the mechanical "
             "response of realistic lattice specimens. (0:50)")


def s15_thanks(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    background(s, DARK)
    text(s, M + 0.1, 2.0, 7.6, 1.2, [[("Thank you!", {"color": ORANGE})]], size=54, font=HEAD,
         bold=True, color=WHITE, name="Thanks")
    text(s, M + 0.1, 3.3, 7.4, 0.9, ["Questions?"], size=36, font=HEAD, color=WHITE,
         name="Questions")
    text(s, M + 0.1, 5.55, 7.4, 1.0,
         [[("Jamie Carpenter", {"bold": True, "color": WHITE})],
          "An AI diagnostician for a lattice-stiffness surrogate  ·  AM/ME/CE 295"],
         size=16, color=SOFT, space=4, name="Byline")
    for i, n in enumerate(["cub_Z06.0_E1", "tet_Z04.0_E5", "cub_Z12.0_E19"]):
        x, y = 8.75 + (i % 2) * 2.1, 0.95 + i * 1.95
        card(s, x, y, 1.85, 1.85, fill=WHITE, name=f"Cell card {i + 1}")
        pic = s.shapes.add_picture(cropped(CELLS / f"{n}.png"), Inches(x + 0.12), Inches(y + 0.1),
                                   height=Inches(1.65))
        pic.left = Inches(x + (1.85 - pic.width / 914400) / 2)
        pic.name = f"Cell {n}"
    number(s, len(prs.slides), dark=True)
    notes(s, "Thank you. I am happy to take questions.")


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


def b5_ai_cost(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    title(s, "Backup: what the AI decisions cost")
    picture(s, FIG / "slide11_cost.png", M, 1.4, W - 2 * M, 3.9, name="AI cost vs training")
    text(s, M, 5.5, W - 2 * M, 0.8,
         ["Per 44 CPU-hour planted-fault study: total AI call time and cost against training "
          "CPU-hours. One to five decisions per study, about US$0.05–0.07 each."], size=15)
    backup_label(s)
    notes(s, "If asked about cost: the AI decisions cost 52 cents across all three studies, and "
             "the calls took seconds to about a minute per study, against 30 to 40 CPU-hours of "
             "training each. The cost of the approach is the training, not the LLM.")


def main() -> None:
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    for build in (s1_title, s1b_what_is, s2_lattices, s3a_why_surrogate, s3_surrogate, s4_error, s5_question, s5b_symptoms,
                  s6_system, s7_checks, s8_budget, s9_fair, s10_results,
                  s12_conclusion, s15_thanks, b1_cost, b2_rules, b3_planted, b4_nofault, b5_ai_cost):
        build(prs)
    prs.core_properties.title = "An AI diagnostician for a lattice-stiffness surrogate"
    prs.core_properties.author = "Jamie Carpenter"
    prs.save(OUT)
    print("wrote", OUT, f"({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
