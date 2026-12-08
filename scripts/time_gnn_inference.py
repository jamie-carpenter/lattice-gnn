"""Time GNN stiffness prediction on the full catalog (for the presentation's cost comparison).

Usage (repo root): .venv/Scripts/python scripts/time_gnn_inference.py [runs/main-full-pd]
Prints wall and CPU seconds to predict all catalog lattices (graph building excluded and timed
separately), threads used, and the per-lattice cost.
"""
import json, sys, time
from pathlib import Path

import torch

from lattice_gnn.data import build_graphs, load_dataset
from lattice_gnn.evaluate import predict
from lattice_gnn.model import LatticeGNN

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/main-full-pd")
config = json.loads((run / "config.json").read_text())
model, _ = LatticeGNN.load(run / "model.pt")
graphs = load_dataset(config["paths"])           # cached graphs of the whole catalog
n = len(graphs)

t0w, t0c = time.perf_counter(), time.process_time()
build_graphs(Path("data/raw/subset_2000.txt"))   # graph construction, 2,000 lattices
bw, bc = time.perf_counter() - t0w, time.process_time() - t0c

predict(model, graphs[:512])                     # warm-up
times = []
for _ in range(3):
    t0w, t0c = time.perf_counter(), time.process_time()
    with torch.no_grad():
        predict(model, graphs)
    times.append((time.perf_counter() - t0w, time.process_time() - t0c))
w, c = min(times)
print(f"model {run}, threads {torch.get_num_threads()}, lattices {n}")
print(f"predict all: wall {w:.2f} s, CPU {c:.2f} s; per lattice: wall {1e3*w/n:.3f} ms, CPU {1e3*c/n:.3f} ms")
print(f"graph building: 2000 lattices wall {bw:.2f} s, CPU {bc:.2f} s; per lattice {1e3*bw/2000:.2f} ms")
history = json.loads((run / "history.json").read_text())
print("training compute:", history.get("compute"))
