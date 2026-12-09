"""Re-score the units_low_lr runs on clean validation labels (final-report review, 2026-12-08).

The units_low_lr case shifts the six log10 moduli of validation family tet_Z04.8 by +1 (x10), so
every loss in those studies was measured against corrupted labels. This script loads each trial's
saved model and evaluates it on (a) the same faulted validation set, as a check that the stored
loss is reproduced, (b) the clean validation set, and (c) the clean set without tet_Z04.8.
Nothing in runs/ is modified.

Usage (repo root):
    .venv/Scripts/python scripts/clean_val_loss.py   # -> reports/final_report/clean_val_loss.json
"""
from __future__ import annotations

import json
from pathlib import Path

from lattice_gnn.data import load_dataset
from lattice_gnn.evaluate import is_positive_definite, predict
from lattice_gnn.model import LatticeGNN
from lattice_gnn.splits import apply_split, load_split
from lattice_gnn.splits import family
from lattice_gnn.training import plant_label_faults

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "reports" / "final_report" / "clean_val_loss.json"
METHODS = ("optuna", "agent", "rules")


def main() -> None:
    cache = {}
    results = {}
    for method in METHODS:
        study = RUNS / f"planted-units_low_lr-{method}-44"
        trials = json.loads((study / "trials.json").read_text())["trials"]
        rows, cpu = [], 0.0
        for t in sorted(trials, key=lambda r: r["number"]):
            cpu += t.get("cpu_hours") or 0.0
            run = study / t["run_id"]
            config = json.loads((run / "config.json").read_text())
            key = tuple(config["paths"])
            if key not in cache:
                cache[key] = load_dataset(config["paths"])
            graphs = cache[key]
            split = load_split(run / "split.json")
            _, val_clean, _ = apply_split(graphs, split)
            _, val_fault, _ = apply_split(plant_label_faults(graphs, config["label_faults"]), split)
            model, _ = LatticeGNN.load(run / "model.pt")
            faults = {f["family"] for f in config["label_faults"]}
            val_rest = [g for g in val_clean if family(g.name) not in faults]
            _, _, loss_fault = predict(model, val_fault)
            pred, _, loss_clean = predict(model, val_clean)
            _, _, loss_rest = predict(model, val_rest)
            row = dict(number=t["number"], run_id=t["run_id"], cpu_hours_cum=cpu,
                       stored=t["value"], faulted=loss_fault, clean=loss_clean,
                       clean_without_faulted_family=loss_rest,
                       non_pd=int((~is_positive_definite(pred)).sum()))
            rows.append(row)
            print(f"{method:6s} #{t['number']:2d}  stored {t['value']:.4f}  faulted {loss_fault:.4f}  "
                  f"clean {loss_clean:.4f}  clean w/o family {loss_rest:.4f}  cum {cpu:5.1f} h")
        results[method] = rows
    summary = {}
    for method, rows in results.items():
        best_stored = min(rows, key=lambda r: r["stored"])
        summary[method] = {
            "best_by_stored_loss": {k: best_stored[k] for k in ("run_id", "stored", "clean",
                                                                 "clean_without_faulted_family")},
            "best_clean": min(r["clean"] for r in rows),
            "best_clean_without_faulted_family": min(r["clean_without_faulted_family"] for r in rows),
        }
    OUT.write_text(json.dumps({"summary": summary, "trials": results}, indent=1))
    print(json.dumps(summary, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
