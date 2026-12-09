# 10-minute talk: outline (agreed 2026-12-08)

Audience: general scientific, not necessarily experts in solid mechanics or machine learning.
Emphasis: the agent diagnostician. Call the model a **surrogate** (a neural network trained on simulation
results that stands in for them); say once that it is a graph neural network because a lattice is nodes
and struts.

Working title: *An AI Diagnostician for a Lattice-Stiffness Surrogate: Does an LLM Agent Beat Plain Search?*

| # | Slide | Time |
|---|---|---|
| 1 | Title | 0:15 |
| 2 | Lattices: shape, not just density, sets stiffness | 1:00 |
| 3 | Why a surrogate: many questions, not one | 1:00 |
| 4 | How we measure error, and where the surrogate fails | 0:50 |
| 5 | The question, and why it is hard | 0:50 |
| 6 | The system | 1:00 |
| 7 | Keeping the agent honest | 0:50 |
| 8 | Lesson 1: the budget must charge real cost | 0:40 |
| 9 | Fair test: planted faults, three deciders | 0:50 |
| 10 | Results | 1:15 |
| 11 | What broke, and where humans stay | 0:45 |
| 12 | Conclusion and outlook | 0:45 |

Trim slides 8 and 11 first if a rehearsal runs long.

## Slide content

**2. Lattices.** Our own stiffness vs relative density chart (not a copied published figure): ideal
stretch-dominated (slope 1) and bending-dominated (slope 2) lines, with four catalog cells at ρ̄ = 0.01 and
small cell images beside them. Ex/Es from the catalog:

| Cell | Z | Ex/Es |
|---|---|---|
| `cub_Z06.0_E1` (simple cubic) | 6 | 3.3e-3 |
| `tet_Z04.0_E5` | 4 | 2.5e-3 |
| `cub_Z12.0_E19` | 12 | 1.1e-3 |
| `cub_Z08.0_E3` (body-centred cubic) | 8 | 9.2e-6 |

360-fold spread; connectivity alone does not order them (Z = 4 stiffer than Z = 12).

**3. Why a surrogate.** FE 61–341 CPU-s per cell per load case, 12–67 days for 17,087 cells. Surrogate:
about 10 CPU-hours to train once, then 1.3 min (5.9 min with graph building) for the whole catalog; these
are prediction times only. Break-even after about 105–590 cells. Payoff: screening, density sweeps,
optimization and inverse design; the network is differentiable and can supply gradients.

**4. Error.** Train on some families, test on unseen families. Loss = standardized MSE over the nine
outputs (1.0 = guessing the average); median modulus error (%); non-PD rate (physically impossible
predictions). Baseline (our own; nothing comparable published on this catalog): 25–39% median modulus
error, 9.5% non-PD on 67 unseen families. Agent studies use the 2,000-lattice subset, so their losses
(about 0.2–0.5) are not comparable with the full-catalog model.

**5. Question.** Can an AI agent make the "read the errors and decide" step better than automated search
on the same CPU-hour budget? Optuna searches learning rate, weight decay, width (64–512), depth (2–6), batch size and
two switches (augmentation, PD layer), and only sees the score. One symptom, several causes: non-PD from
an unconstrained output layer or from under-training; high error on one family from a poor learning rate,
corrupted labels (units error) or a genuinely different family.

**6. System.** Architecture figure with the literature agent shown. One AI decision per round (retune,
change structure, escalate); everything else is code. Literature agent: finds papers; I checked its page
citations against the PDFs by hand (10 of 11 held).

**7. Checks.** Before: JSON format, validator (ranges, menu, repeats of failed options, budget, max three
structural changes), human approval of structural changes. After: "improved" only beyond seed noise
(0.02), PD check on every prediction. On the agent: hidden answer keys (unit-tested), 10-call consistency,
failed call stops the run.

**8. Budget.** Lab Report 3 pilot with a 20-run budget: width-512 runs took 11–20 h each, 4 of 5 trained
badly, pilot took six days; the agent paid nothing. Switched to CPU-hours; the agent sees each run's cost;
standby does not count.

**9. Fair test.** Optuna, rule table, agent at 44 CPU-hours each. Planted faults with answer keys written in
advance: `units_low_lr` (training too slow), `collapse`, `width_trap` (size trap).

**10. Results.** Progress figure, counting only runs within 44 CPU-hours. Agent beat Optuna on 2 of 3
(0.308 vs 0.406; 0.233 vs 0.534), lost `width_trap` (0.230 vs 0.199). Passed 1 of 4 answer-key checks:
1 of 3 fixes, 0 of 1 diagnoses (never named the corrupted family), so the pre-registered success
criterion was not met. Same decision type across 10 repeated calls.

**11. What broke.** Expired Claude Code sign-in: errors were logged as escalations, so a study could have
run on fake decisions; a failed call now stops the run. Humans write answer keys, approve structural
changes, read the agent's reasoning. Cost US$0.05–0.11 per decision, US$0.52 for all three
studies, against 30–40 CPU-hours of training per study.

**12. Conclusion and outlook.** An LLM can be an effective adaptive controller of the search without yet
being a reliable diagnostician: it beat plain search when the report pointed to a training problem, but
did not name the planted causes. Moving forward: checked, fast surrogates toward
predicting how manufacturing defects (strut thickness variation, waviness, missing struts, misplaced nodes)
knock down lattice stiffness.

**Backup slides:** cost calculation; rule-table logic; full planted-case table; no-fault study (no search
beat the untuned model).
