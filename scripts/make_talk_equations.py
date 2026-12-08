"""Equation images for the talk deck (python-pptx cannot write native equations).

Usage (repo root):
    .venv/Scripts/python scripts/make_talk_equations.py

Writes reports/figures/talk/eq_error.png and eq_loss.png (transparent, STIX maths like the figures):
  eq_error  the median modulus error as lattice_gnn.evaluate computes it. Moduli are predicted as
            log10, and the error is 10^|log10(E_hat/E)| - 1 = max(E_hat/E, E/E_hat) - 1, a ratio error
            that treats over- and under-prediction alike.
  eq_loss   the standardized mean squared error of the final report (Sec. III): N validation
            lattices, nine targets (log10 moduli and couplings), sigma_k the training-set std.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "reports" / "figures" / "talk"
INK = "#191919"

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "serif",
                     "font.serif": ["STIXGeneral", "Times New Roman"]})

EQUATIONS = {
    "eq_error": r"$e_{\mathrm{med}} = \mathrm{median}_n \left[\, \max\left(\dfrac{\hat E_n}{E_n},"
                r"\, \dfrac{E_n}{\hat E_n}\right) - 1 \right] \times 100\%$",
    "eq_loss": r"$L = \dfrac{1}{9N} \; \sum_{n=1}^{N} \;\; \sum_{k=1}^{9}"
               r"\left( \dfrac{\hat y_{nk} - y_{nk}}{\sigma_k} \right)^{2}$",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, tex in EQUATIONS.items():
        fig = plt.figure(figsize=(6, 1), dpi=300)
        fig.text(0, 0.5, tex, fontsize=20, color=INK, va="center", ha="left")
        fig.savefig(OUT / f"{name}.png", transparent=True, bbox_inches="tight", pad_inches=0.03)
        plt.close(fig)
        print("wrote", OUT / f"{name}.png")


if __name__ == "__main__":
    main()
