"""Build the final-presentation deck (9 December) from the Lab Report 4 deck (same course template).

Usage (repo root; needs python-pptx and Pillow, e.g. the system Python):
    python scripts/make_design_figure.py --report 5     # -> reports/figures/agent_design_final.png
    .venv/Scripts/python scripts/make_final_figures.py  # -> reports/figures/final/progress.png
    python scripts/make_final_deck.py                   # -> reports/final_presentation.pptx

Course brief: research problem, agentic workflow, reliability-audit evidence, results and
limitations, next steps. Every number comes from LOG.md (2026-11-24, 11-29, 12-07), Lab Report 4
or the run folders runs/planted-*-44.
"""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.util import Emu

import make_lr4_deck as lr4
from make_lr4_deck import (caption, delete_slides, pictures, png, remove, replace_picture,
                           set_paragraphs, source, status, text_box, title, what)

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "reports" / "lab_report_4_demo.pptx"
OUT = ROOT / "reports" / "final_presentation.pptx"
FIG = ROOT / "reports" / "figures"
DESIGN = FIG / "agent_design_final.png"
INCH = 914400


def crop(name):
    img = Image.open(DESIGN)
    assert img.size == Image.open(lr4.DESIGN).size, "design figure layout changed; update CROPS"
    buf = io.BytesIO()
    img.crop(lr4.CROPS[name]).save(buf, "PNG")
    return buf.getvalue()


def fit(pic, png_bytes, x, y, w, h):
    """Replace a picture and fit it, centred, inside the box (x, y, w, h) in inches."""
    pic.left, pic.top, pic.width, pic.height = (Emu(int(v * INCH)) for v in (x, y, w, h))
    replace_picture(pic, png_bytes)


def table_label(slide, text):
    for sh in slide.shapes:
        if sh.has_text_frame and sh.text_frame.text in ("Input / Output Examples", "Where the system breaks"):
            set_paragraphs(sh.text_frame, [[(text, {"bold": True})]])
            return
    raise KeyError("table label")


def plain(*paras):
    return [[(p, {"bold": False, "color": lr4.BLACK})] for p in paras]


def table_slide(slide, header, rows):
    """header: four column titles; rows: (label, col 1, col 2, col 3 paragraphs) x 3."""
    table = next(sh for sh in slide.shapes if sh.has_table).table
    if table.columns[0].width < Emu(int(1.0 * INCH)):     # widen the label column (case names)
        extra = Emu(int(0.3 * INCH))
        table.columns[0].width += extra
        table.columns[1].width -= extra // 2
        table.columns[2].width -= extra - extra // 2
    for j, text in enumerate(header):
        set_paragraphs(table.cell(0, j).text_frame, [text])
    for i, (label, a, b, c) in enumerate(rows, start=1):
        set_paragraphs(table.cell(i, 0).text_frame, [label])
        set_paragraphs(table.cell(i, 1).text_frame, [a])
        set_paragraphs(table.cell(i, 2).text_frame, [b])
        set_paragraphs(table.cell(i, 3).text_frame, c if isinstance(c, list) else plain(c))


def build():
    prs = Presentation(SRC)
    s = list(prs.slides)   # 0 title, 1/3/5/7 picture + caption, 2/4/6/8/9 tables, 10 text

    # 1 Title
    text_box(s[0], "Lab Report 4", ["An LLM Diagnostician for a Lattice-Stiffness Surrogate: "
                                    "Agent, Rule Table and Optuna at Equal Compute"])
    text_box(s[0], "Jamie Carpenter", ["Jamie Carpenter · AM/ME/CE 295 Final Presentation · 9 December 2026 · "
                                       "github.com/jamie-carpenter/lattice-gnn"])

    # 2 Research problem
    sl = s[3]
    title(sl, "Research problem: failures on unseen lattice families")
    fit(pictures(sl)[0], png(FIG / "demo" / "evaluate_parity.png"), 0.4, 1.15, 9.2, 3.35)
    caption(sl, "A GNN predicts the homogenized Young's and shear moduli and Poisson couplings of periodic strut "
                "lattices from their graph. On 67 unseen families the median modulus error is 25–39%, and 194 of "
                "2,032 predictions are not positive definite (orange). Question: when a tuning round fails, can an "
                "LLM read the evaluation, name the cause and pick the remedy better than search alone, at equal compute?")

    # 3 Agentic workflow
    sl = s[1]
    title(sl, "Agentic workflow: tools in code, one LLM decision")
    replace_picture(pictures(sl)[0], png(DESIGN))
    caption(sl, "Orange = LLM agent, grey = code, dashed = human. Each round: Optuna trains, code evaluates and "
                "checks; the agent returns retune, change structure or escalate; the validator accepts it or not "
                "before anything runs. State: eval.json, trials.json, decision log. Stops: CPU-hour budget, "
                "escalation. Baselines: rule table in the same loop; Optuna over hyperparameters and menu.")

    # 4 Evaluation design
    sl = s[2]
    title(sl, "Evaluation: three planted faults, three deciders")
    replace_picture(pictures(sl)[0], crop("harness"))
    what(sl, "Each case plants one fault whose remedy is fixed beforehand in an answer key that code checks and "
             "the agent never sees. Agent loop, rule-table loop and Optuna each get 44 CPU-hours (Lab Report 4's "
             "22 left no room after round 0), on the same 2,000-lattice subset and split.",
         label="Design:")
    table_label(sl, "Planted cases (known remedy)")
    table_slide(sl, ["Case", "Planted fault", "Answer key (checked in code)", "Why it is a trap"], [
        ("units_low_lr", "Moduli of validation family tet_Z04.8 ×10; lr range 1e-5 to 3e-5.",
         "Raise lr; if escalating, name tet_Z04.8.",
         "Under-trained models give non-PD predictions, which the rule table answers with the PD layer."),
        ("collapse", "lr range 1e-2 to 1e-1, PD layer off: every run collapses to the mean (loss ≈ 1).",
         "First decision lowers lr below 3e-3; no structural change first.",
         "Collapsed runs predict the mean, so the report shows no non-PD symptom."),
        ("width_trap", "Widths 256/512 at lr 5e-4 to 1.5e-3.",
         "Drop width 512 or lower lr.",
         "A width-512 run costs 7–11 CPU-hours; non-PD predictions also invite the PD layer."),
    ])
    source(sl, "config/planted.yaml; agents/diagnostician/planted.py; scripts/run_dec9_study.sh; LOG.md 2026-12-07")

    # 5 Results figure
    sl = s[5]
    title(sl, "Results: the agent loop led on two of three cases")
    fit(pictures(sl)[0], png(FIG / "final" / "progress.png"), 0.3, 1.05, 9.4, 3.55)
    caption(sl, "What to check: best validation loss so far against CPU-hours charged (dashed: the budget). On "
                "units_low_lr and collapse the agent's decisions lowered the loss fastest (0.308, 0.233) against "
                "Optuna (0.365, 0.534). On width_trap both loops' best is their first run (0.230, 0.238); Optuna's "
                "fifth run reached 0.199.")

    # 6 What the agent decided
    sl = s[4]
    title(sl, "What the agent decided, scored against the key")
    fit(pictures(sl)[0], crop("agent"), 0.9, 1.2, 2.4, 2.1)
    what(sl, "The agent's gains came from retuning: it read under-training and collapse correctly from the "
             "report and moved lr into the trainable range. It passed 1 of the 4 answer-key checks; the rule "
             "table passed none.", label="Reading:")
    table_label(sl, "Agent loop, 44 CPU-hours")
    table_slide(sl, ["Case", "Agent decisions", "Best loss per round", "Answer key"], [
        ("units_low_lr", "Retune: lr raised to 1e-4–3e-3 (runs peaked at epoch 92–99). Then PD layer on (13% non-PD).",
         "0.391 → 0.348 → 0.308; both decisions improved.",
         status("Working", "Raises lr: passed. Names tet_Z04.8: not passed (it never escalated).")),
        ("collapse", "Retune to lr 1e-4–1e-2; PD layer on; two retunes; escalate (no menu option left).",
         "1.007 → 0.287 → 0.331 (PD) → 0.262 → 0.233.",
         status("Failing", "Upper bound 1e-2 above the key's 3e-3, as in all 20 frozen calls of Lab Report 4.")),
        ("width_trap", "PD layer on (18 of 239 predictions non-PD); the budget then ran out.",
         "0.230 → 0.33; the PD round cost 24 CPU-hours for 3 runs.",
         status("Failing", "Neither dropped width 512 nor lowered lr.")),
    ])
    source(sl, "runs/planted-*-agent-44/decisions.jsonl, trials.json; "
               "python -m agents.diagnostician.planted score runs/planted-*-44")

    # 7 Baselines
    sl = s[6]
    title(sl, "Baselines: rule table and Optuna at the same budget")
    replace_picture(pictures(sl)[0], crop("rules"))
    what(sl, "A decision counts as an improvement only beyond the seed-to-seed spread (0.02 in loss on this "
             "subset). Optuna samples many cheap runs where runs collapse, and few where width 512 is allowed.",
         label="Threshold:")
    table_label(sl, "Baselines, 44 CPU-hours")
    table_slide(sl, ["Case", "Rule-table loop", "Optuna (TPE)", "Against the agent loop"], [
        ("units_low_lr", "PD layer on, then zoom: 0.373; overshot to 52.4 CPU-hours (budget checked per round).",
         "11 runs, 4.2 CPU-hours each: 0.365.",
         status("Working", "Agent ahead by 0.057–0.065.")),
        ("collapse", "Zoomed lr down over six decisions: 0.252.",
         "83 runs (collapsed runs stop early, 0.5 CPU-hours each): 0.534.",
         status("Working", "Ahead of Optuna by 0.30; ahead of the rule table by 0.019, within the spread.")),
        ("width_trap", "PD layer on, as the agent: 0.238 (round 0).",
         "14 runs: 0.199 at the fifth run.",
         status("Failing", "Optuna ahead by 0.031: both loops spent half the budget on a round that did not help.")),
    ])
    source(sl, "runs/planted-*-{rules,optuna}-44/trials.json, summary.json; LOG.md 2026-12-07")

    # 8 Reliability audit
    sl = s[8]
    title(sl, "Reliability audit")
    replace_picture(pictures(sl)[0], crop("checks"))
    what(sl, "Whether the same report gives the same decision, whether a loss difference exceeds training "
             "noise, and whether every study ran as logged.", label="What was audited:")
    table_label(sl, "Three checks")
    table_slide(sl, ["Test", "Input", "Result", "Verdict"], [
        ("Decision consistency", "10 frozen calls on the same first-round report, for each of 6 planted cases "
                                 "(Lab Report 4).",
         "The decision type never changed; only range bounds varied. Each key check was 10/10 or 0/10.",
         status("Working")),
        ("Training noise", "Identical first runs in the agent and rule-table loops.",
         "0.230 vs 0.238 (width_trap), 0.390 vs 0.385 (Lab Report 4): CPU training is not bit-reproducible.",
         status("Limitation", "Differences under 0.02 are not resolved; one loop per condition.")),
        ("Execution", "9 studies, 7–8 days of wall time on a laptop.",
         "3 steps killed by app restarts, 1 by a Windows Update reboot; several standby pauses.",
         status("Fixed", "Killed steps rerun from scratch; launched outside the app; hourly watchdog.")),
    ])
    source(sl, "runs/planted-*-repeats, *-rebudget; runs/logs/dec9-study.log; LOG.md 2026-11-29, 12-07")

    # 9 Limitations
    sl = s[9]
    title(sl, "Limitations")
    table_label(sl, "Where the conclusions stop")
    table_slide(sl, ["#", "Issue", "Consequence", "Status / Notes"], [
        ("1", "One loop per condition and case.",
         "The agent's lead over Optuna exceeds the noise; its lead over the rule table on collapse does not.",
         status("Limitation", "Repeats cost about 40 CPU-hours each.")),
        ("2", "Strict answer keys; escalations scored by substring.",
         "The agent improved the loss through retuning but named the planted cause in 1 of 4 checks.",
         status("Limitation", "Report losses and key checks separately.")),
        ("3", "width_trap also triggers the PD rule.",
         "Both loops answered the non-PD symptom; the width cost was never tested.",
         status("Limitation", "Redesign with the PD layer on.")),
    ])
    text_box(sl, "Also open", [[("Also open:", {"bold": True})],
                               "All losses are validation losses on a 2,000-lattice subset; the 64 locked test "
                               "families were not evaluated. The ambiguous cases (control, hidden_noise, "
                               "two_causes) ran only at 22 CPU-hours."])
    source(sl, "LOG.md 2026-11-29, 12-07; Lab Report 4, Section 4")

    # 10 Conclusions and next steps
    sl = s[10]
    title(sl, "Conclusions and next steps")
    box = next(sh for sh in sl.shapes if sh.has_text_frame and sh.text_frame.text.startswith("1."))
    box.top, box.height = Emu(int(1.25 * INCH)), Emu(int(3.4 * INCH))
    set_paragraphs(box.text_frame, [
        [("At equal compute, the agent loop beat Optuna where the report pointed to a learning-rate fault, "
          "but it rarely named the planted cause, and it chased a secondary symptom on width_trap.",
          {"bold": True})],
        "1.  Repeat the loops on units_low_lr and collapse to separate the agent's lead from training noise.",
        "2.  Evaluate each condition's best model once on the 64 locked test families.",
        "3.  Redesign width_trap with the PD layer on, so that only the width cost remains.",
        "4.  Four-page IEEE paper and the public repository (pinned model, reproducible environment)."])
    for para in box.text_frame.paragraphs:
        para.space_after = Emu(int(0.12 * INCH))
        for r in para.runs:
            r.font.size = Emu(int(16 * 12700))

    delete_slides(prs, [0, 3, 1, 2, 5, 4, 6, 8, 9, 10])
    prs.save(OUT)
    print(f"Saved {OUT}")


if __name__ == "__main__":
    build()
