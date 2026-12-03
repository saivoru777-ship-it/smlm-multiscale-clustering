#!/usr/bin/env python3
"""
Final merge-parameter sweep -- GRID ONLY.

Runs exactly the grid and reference arm registered in
results/PREREGISTRATION_final_sweep.md (commit a015427). Performs NO selection
and applies NO criterion: that is scripts/final_sweep_select.py, kept separate so
the selection logic can be audited against the pre-registration instead of being
entangled with the run.

Generators are imported from diagnose_pipeline_fpr.py rather than copied, so the
data-generating code is bit-identical to the validated earlier runs.

Writes incrementally and is resumable: a cell already present in the output JSON
is skipped, so an interrupted run can be restarted without losing work or
changing any seed.

Usage:  ./run_py.sh scripts/final_sweep_grid.py
"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from smlm_clustering.validation.comprehensive_study import _run_pipeline

_here = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "_diag", _here / "diagnose_pipeline_fpr.py")
_diag = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_diag)
make_positions, build = _diag.make_positions, _diag.build

# --- fixed by the pre-registration, section 4 ---
WINDOWS = [10, 15, 20, 25, 30, 40]
TUNE_DARK, HELDOUT_DARK = [1, 5], [3, 10]
TUNE_SEED_BASE, HELDOUT_SEED_BASE = 1000, 5000
REPS = 50
N_MOLECULES = 5000
N_MOCKS = 20
R_LATERAL = 75.0
OUT = Path("results/final_sweep_grid.json")


def run_cell(mean_dark, window, f_clust, seed_base, use_mol):
    det, merged, pv, ps = [], [], [], []
    for rep in range(REPS):
        seed = seed_base + rep
        mol, nb, noise, ph = make_positions(N_MOLECULES, seed, f_clust)
        ds = build(mol, nb, noise, ph, mean_dark, seed, f_clust)
        r = _run_pipeline(ds, n_mocks=N_MOCKS,
                          r_lateral=R_LATERAL, r_axial=2 * R_LATERAL,
                          max_dark_frames=window,
                          use_molecule_positions=use_mol,
                          run_baselines=False)
        det.append(bool(r["ms_detected"]))
        merged.append(int(r.get("n_merged", -1)))
        pv.append(float(r["ms_p_variance"]))
        ps.append(float(r["ms_p_skewness"]))
    k = int(np.sum(det))
    return {
        "mean_dark_frames": mean_dark, "max_dark_frames": window,
        "f_clust": f_clust, "seed_base": seed_base,
        "use_molecule_positions": use_mol,
        "reps": REPS, "n_detected": k,
        "rate": k / REPS,
        "merge_ratio": float(np.mean(merged)) / N_MOLECULES,
        "mean_p_variance": float(np.mean(pv)),
        "mean_p_skewness": float(np.mean(ps)),
    }


def main():
    cells = {}
    if OUT.exists():
        cells = json.loads(OUT.read_text()).get("cells", {})
        print(f"resuming: {len(cells)} cell(s) already done", flush=True)

    plan = []
    # reference arm (pre-reg section 3), one per seed set
    for base, split in ((TUNE_SEED_BASE, "tune"), (HELDOUT_SEED_BASE, "heldout")):
        plan.append((f"REFERENCE molecule-positions [{split}]", None, 10, 0.0, base, True))
    # the grid (pre-reg section 4)
    for split, darks, base in (("tune", TUNE_DARK, TUNE_SEED_BASE),
                               ("heldout", HELDOUT_DARK, HELDOUT_SEED_BASE)):
        for d in darks:
            for w in WINDOWS:
                plan.append((f"[{split}] dark {d}f window {w}f", d, w, 0.0, base, False))

    t_start = time.time()
    for i, (label, d, w, f, base, use_mol) in enumerate(plan, 1):
        if label in cells:
            continue
        t0 = time.time()
        cells[label] = run_cell(d, w, f, base, use_mol)
        c = cells[label]
        OUT.write_text(json.dumps({
            "preregistration": "results/PREREGISTRATION_final_sweep.md",
            "preregistration_commit": "a015427",
            "settings": {
                "windows": WINDOWS, "tune_dark": TUNE_DARK,
                "heldout_dark": HELDOUT_DARK, "reps": REPS,
                "n_molecules": N_MOLECULES, "n_mocks": N_MOCKS,
                "r_lateral": R_LATERAL, "alpha": 0.05,
                "tune_seed_base": TUNE_SEED_BASE,
                "heldout_seed_base": HELDOUT_SEED_BASE,
            },
            "cells": cells,
        }, indent=2))
        print(f"[{i}/{len(plan)}] {label:38s} rate={c['rate']:5.2f} "
              f"({c['n_detected']}/{REPS})  merge={c['merge_ratio']:4.2f}x  "
              f"p_var={c['mean_p_variance']:.3f}  "
              f"[{time.time()-t0:.0f}s, total {(time.time()-t_start)/60:.0f}m]",
              flush=True)
    print(f"\ndone, wrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())
