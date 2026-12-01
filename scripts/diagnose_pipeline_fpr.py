#!/usr/bin/env python3
"""
Why is the full-pipeline false positive rate 100%?

The manuscript reports a 100% pipeline FPR when simulated blinking and
correction are included, and attributes it to the blinking simulation model
rather than to the test. This script tests that attribution directly.

The suspect is validation/synthetic_scenarios.py:320,

    frames = np.sort(rng.integers(1, n_frames + 1, n_blinks))

which places each molecule's ~5 blinks independently and uniformly over all
500 frames. The mean gap between one molecule's consecutive blinks is then
n_frames / n_blinks ~ 100 frames, while BlinkingCorrector merges only across
max_dark_frames = 5. So almost nothing merges, each molecule survives as ~5
localizations scattered within ~15 nm, and a CSR field is no longer CSR by the
time the test sees it. Real fluorophores blink in bursts with dark times of a
few frames, not uniformly across an entire acquisition.

The intervention is the temporal model and nothing else. Molecule positions,
per-molecule blink counts and localization noise are generated from a fixed
seed and reused bit-identically across every condition; only frame assignment
differs. Everything downstream -- correction, mocks, the multiscale test,
the p-values -- is the published pipeline (_run_pipeline), unmodified.

Design. Merging requires BOTH spatial and temporal adjacency, and the two
have been tested only one at a time:

  - Experiment C4 (manuscript line 755) swept r_lateral over 10-75 nm under the
    uniform temporal model and found FPR = 1.0 throughout, reading this as
    "radius-independent, therefore a simulation artifact". But under the uniform
    model a molecule's blinks are ~100 frames apart, so the 5-frame temporal
    window blocks every merge however large the radius is.
  - Conversely, at r_lateral = 30 nm only 48.9% of same-molecule blink pairs are
    spatially linkable (pair separation has sigma = sigma_xy * sqrt(2) = 21.2 nm,
    so 30 nm is 1.41 sigma, not the "1-2x localization precision" the
    corrector's docstring assumes). Even with consecutive frames, one molecule
    fragments into 2.05 components on average and only 33.8% merge fully.

So each prior sweep relaxed one constraint while the other still bound. This
script crosses them: {uniform, burst} x {r_lateral 30, 75}. The prediction is
that the FPR falls to near nominal only when both are relaxed together. A
molecule-positions control reproduces the manuscript's own ~9% figure to show
the harness is faithful, and an f_clust = 0.15 arm checks that the larger
radius does not destroy real clusters by over-merging.

Usage:  ./run_py.sh scripts/diagnose_pipeline_fpr.py [--reps N] [--out PATH]
"""
import argparse
import json
import sys
import time

import numpy as np

from smlm_clustering.validation.benchmark_runner import SyntheticSMLMDataset
from smlm_clustering.validation.comprehensive_study import _run_pipeline

N_FRAMES = 500
N_BLINKS_MEAN = 5.0
SIGMA_XY = 15.0
SIGMA_Z = 35.0
ROI_NM = 5000.0
ALPHA = 0.05


def make_positions(n_molecules, seed, f_clust=0.0):
    """Molecule positions, blink counts and noise. Identical across conditions."""
    rng = np.random.default_rng(seed)
    n_clust = int(round(f_clust * n_molecules))
    mol = rng.uniform(0, ROI_NM, (n_molecules - n_clust, 3))
    if n_clust:
        centres = rng.uniform(0, ROI_NM, (20, 3))
        pick = rng.integers(0, 20, n_clust)
        mol = np.vstack([mol, np.clip(
            centres[pick] + rng.normal(0, 75.0, (n_clust, 3)), 0, ROI_NM)])
    n_blinks = np.maximum(1, rng.poisson(N_BLINKS_MEAN, n_molecules))
    total = int(n_blinks.sum())
    noise = np.hstack([
        rng.normal(0, SIGMA_XY, (total, 2)),
        rng.normal(0, SIGMA_Z, (total, 1)),
    ])
    photons = rng.uniform(500, 3000, total)
    return mol, n_blinks, noise, photons


def assign_frames(n_blinks, mean_dark, seed):
    """
    Frame numbers per localization.

    mean_dark is None  -> the current model: uniform over the whole acquisition.
    mean_dark is a int -> burst model: the molecule switches on at a uniformly
                          random frame, then successive blinks are separated by
                          a geometric dark gap with this mean. Blinks falling
                          past the end of the acquisition are dropped, which is
                          what happens physically.
    """
    rng = np.random.default_rng(seed)
    out, keep = [], []
    for i, nb in enumerate(n_blinks):
        if mean_dark is None:
            f = np.sort(rng.integers(1, N_FRAMES + 1, nb))
            out.append(f)
            keep.append(np.ones(nb, dtype=bool))
        else:
            p = 1.0 / mean_dark
            gaps = rng.geometric(p, nb - 1) if nb > 1 else np.empty(0, dtype=int)
            f = int(rng.integers(1, N_FRAMES + 1)) + np.concatenate(
                [[0], np.cumsum(gaps)])
            alive = f <= N_FRAMES
            out.append(f[alive])
            keep.append(alive)
    return np.concatenate(out), np.concatenate(keep)


def build(mol, n_blinks, noise, photons, mean_dark, seed, f_clust=0.0):
    frames, keep = assign_frames(n_blinks, mean_dark, seed)
    locs = np.repeat(mol, n_blinks, axis=0) + noise
    locs = np.clip(locs, 0, ROI_NM)
    return SyntheticSMLMDataset(
        raw_positions=locs[keep],
        raw_frames=frames,
        raw_photons=photons[keep],
        molecule_positions=mol,
        molecule_labels=np.zeros(len(mol), dtype=int),
        roi_nm=ROI_NM,
        f_clust=f_clust,
        n_clusters=20 if f_clust else 0,
        cluster_radius_nm=75.0 if f_clust else 0.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--n-molecules", type=int, default=5000)
    ap.add_argument("--n-mocks", type=int, default=20)
    ap.add_argument("--sweep-window", action="store_true",
                    help="sweep the corrector's max_dark_frames instead")
    ap.add_argument("--out", default="results/pipeline_fpr_diagnosis.json")
    args = ap.parse_args()

    # (label, mean_dark, r_lateral, f_clust, use_molecule_positions, max_dark)
    if args.sweep_window:
        conditions = [
            (f"dark {d}f, r75, window {w}f", d, 75.0, 0.0, False, w)
            for d in (3, 10) for w in (5, 20, 50)
        ] + [("POWER f=0.15 dark 10f r75 window 50f", 10, 75.0, 0.15, False, 50)]
    else:
        conditions = [
            ("CONTROL molecule positions",  None, 30.0, 0.0, True,  5),
            ("uniform frames,  r_lat 30",   None, 30.0, 0.0, False, 5),
            ("uniform frames,  r_lat 75",   None, 75.0, 0.0, False, 5),
            ("burst 1f,        r_lat 30",      1, 30.0, 0.0, False, 5),
            ("burst 1f,        r_lat 75",      1, 75.0, 0.0, False, 5),
            ("burst 3f,        r_lat 75",      3, 75.0, 0.0, False, 5),
            ("POWER f=0.15 burst 1f r_lat 75", 1, 75.0, 0.15, False, 5),
        ]
    report = {
        "settings": {
            "reps": args.reps, "n_molecules": args.n_molecules,
            "n_mocks": args.n_mocks, "n_frames": N_FRAMES,
            "n_blinks_mean": N_BLINKS_MEAN, "alpha": ALPHA,
            "sigma_xy": SIGMA_XY, "sigma_z": SIGMA_Z,
            "max_dark_frames_in_corrector": 5,
            "r_axial_is": "2 * r_lateral (as in experiment C4)",
        },
        "conditions": {},
    }

    for label, mean_dark, r_lat, f_clust, use_mol, max_dark in conditions:
        det, nmerged, pv, ps = [], [], [], []
        t0 = time.time()
        for rep in range(args.reps):
            seed = 1000 + rep
            mol, nb, noise, ph = make_positions(args.n_molecules, seed, f_clust)
            ds = build(mol, nb, noise, ph, mean_dark, seed, f_clust)
            r = _run_pipeline(ds, n_mocks=args.n_mocks,
                              r_lateral=r_lat, r_axial=2 * r_lat,
                              max_dark_frames=max_dark,
                              use_molecule_positions=use_mol,
                              run_baselines=False)
            det.append(bool(r["ms_detected"]))
            nmerged.append(int(r.get("n_merged", -1)))
            pv.append(float(r["ms_p_variance"]))
            ps.append(float(r["ms_p_skewness"]))
        rate = float(np.mean(det))
        report["conditions"][label] = {
            "mean_dark_frames": mean_dark, "r_lateral": r_lat,
            "max_dark_frames": max_dark,
            "f_clust": f_clust, "use_molecule_positions": use_mol,
            "detection_rate": rate,
            "is_power_not_fpr": f_clust > 0,
            "mean_n_after_merge": float(np.mean(nmerged)),
            "n_molecules_truth": args.n_molecules,
            "overcount_factor": float(np.mean(nmerged)) / args.n_molecules,
            "mean_p_variance": float(np.mean(pv)),
            "mean_p_skewness": float(np.mean(ps)),
            "seconds": round(time.time() - t0, 1),
        }
        kind = "POWER" if f_clust > 0 else "FPR  "
        print(f"{label:32s} {kind}={rate:5.2f}  after-merge={np.mean(nmerged):7.0f} "
              f"({np.mean(nmerged)/args.n_molecules:4.2f}x truth)  "
              f"p_var={np.mean(pv):.3f}  [{time.time()-t0:.0f}s]", flush=True)

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
