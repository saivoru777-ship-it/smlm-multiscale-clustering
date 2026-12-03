#!/usr/bin/env python3
"""
Final sweep -- SELECTION, exactly as registered.

Implements sections 5 and 6 of results/PREREGISTRATION_final_sweep.md
(commit a015427) mechanically. No thresholds, no rule forms and no conditions
are chosen here; every one of them is read off the pre-registration.

Selection uses TUNE rows only. Held-out rows are loaded solely to evaluate an
already-selected k, and are never consulted by the selection itself.
"""
import json
import sys
from pathlib import Path

# --- verbatim from the pre-registration ---
WINDOWS = [10, 15, 20, 25, 30, 40]
TUNE_DARK, HELDOUT_DARK = [1, 5], [3, 10]
MERGE_LO, MERGE_HI = 0.95, 1.10          # sec 5 step 1
FPR_MARGIN = 0.10                        # sec 5 step 2 / sec 6
CP_UPPER_MAX = 0.40                      # sec 6
TPR_MIN = 0.90                           # sec 6
K_CANDIDATES = list(range(2, 41))        # rule: window = k * mean dark time


def clopper_pearson_upper(k, n, alpha=0.05):
    from math import isclose
    if k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):                 # invert the binomial CDF by bisection
        p = (lo + hi) / 2
        # P(X <= k | p) == alpha/2  at the upper limit
        s = sum(_binom(n, i) * p**i * (1 - p)**(n - i) for i in range(k + 1))
        if s > alpha / 2:
            lo = p
        else:
            hi = p
    return (lo + hi) / 2


def _binom(n, k):
    from math import comb
    return comb(n, k)


def nearest_window(w):
    return min(WINDOWS, key=lambda x: (abs(x - w), x))


def main():
    d = json.loads(Path("results/final_sweep_grid.json").read_text())
    cells = d["cells"]

    ref = {}
    grid = {}
    for label, v in cells.items():
        if v["use_molecule_positions"]:
            ref["tune" if "tune" in label else "heldout"] = v
        elif v["f_clust"] == 0.0:
            split = "tune" if "[tune]" in label else "heldout"
            grid[(split, v["mean_dark_frames"], v["max_dark_frames"])] = v

    missing_tune = [(d_, w) for d_ in TUNE_DARK for w in WINDOWS
                    if ("tune", d_, w) not in grid]
    if missing_tune or "tune" not in ref:
        print("CANNOT SELECT: tune grid incomplete:", missing_tune)
        return 1

    ref_fpr = ref["tune"]["rate"]
    cap = ref_fpr + FPR_MARGIN
    print(f"reference arm (molecule positions, tune seeds): FPR = {ref_fpr:.2f} "
          f"({ref['tune']['n_detected']}/{ref['tune']['reps']})")
    print(f"step-2 cap = reference + {FPR_MARGIN:.2f} = {cap:.2f}\n")

    # --- sec 5 steps 1 and 2, applied to every TUNE cell ---
    survivors = {}
    print("TUNE cells, pre-registered filters:")
    for d_ in TUNE_DARK:
        for w in WINDOWS:
            c = grid[("tune", d_, w)]
            m, f = c["merge_ratio"], c["rate"]
            s1 = MERGE_LO <= m <= MERGE_HI
            s2 = f <= cap
            ok = s1 and s2
            why = "kept" if ok else ("step1 merge" if not s1 else "step2 FPR")
            print(f"  dark {d_:>2}f window {w:>2}f  FPR={f:4.2f}  merge={m:4.2f}  -> {why}")
            if ok:
                survivors[(d_, w)] = c
    print()

    # --- sec 5 step 3: k must survive at BOTH tune dark times ---
    viable = []
    for k in K_CANDIDATES:
        ws = {d_: nearest_window(k * d_) for d_ in TUNE_DARK}
        if all((d_, ws[d_]) in survivors for d_ in TUNE_DARK):
            score = sum(abs(survivors[(d_, ws[d_])]["rate"] - ref_fpr)
                        for d_ in TUNE_DARK) / len(TUNE_DARK)
            viable.append((score, k, ws))

    if not viable:
        print("=" * 68)
        print("SELECTION FAILED at section 5, step 3.")
        print("No k survives steps 1-2 at BOTH tune dark times.")
        print("=" * 68)
        surv_dark = sorted({d_ for (d_, _) in survivors})
        print(f"\nTune dark times with at least one surviving window: {surv_dark}")
        for d_ in TUNE_DARK:
            if d_ not in surv_dark:
                best = min((grid[("tune", d_, w)] for w in WINDOWS),
                           key=lambda c: c["rate"])
                print(f"  dark {d_}f: NO window survives. Best achievable FPR over "
                      f"all swept windows = {best['rate']:.2f} at window "
                      f"{best['max_dark_frames']}f (merge {best['merge_ratio']:.2f}), "
                      f"against a cap of {cap:.2f}.")
        print("\nNote: this failure does not depend on the rule's functional form.")
        print("A per-condition oracle choice of window would also miss the cap at")
        print("that dark time, so no rule of ANY form over the swept windows passes.")
        print("\nPre-registration section 7 applies. No held-out evaluation is run,")
        print("because there is no selected k to evaluate.")
        out = {"preregistration_commit": "a015427", "outcome": "FAIL",
               "failed_at": "section 5 step 3",
               "reference_fpr_tune": ref_fpr, "step2_cap": cap,
               "surviving_tune_cells": [{"dark": d_, "window": w,
                                         "fpr": c["rate"],
                                         "merge_ratio": c["merge_ratio"]}
                                        for (d_, w), c in sorted(survivors.items())],
               "selected_k": None}
        Path("results/final_sweep_selection.json").write_text(json.dumps(out, indent=2))
        print("\nwrote results/final_sweep_selection.json")
        return 0

    viable.sort(key=lambda t: (t[0], t[1]))
    score, k, ws = viable[0]
    print(f"SELECTED k = {k}  (window = {k} * mean dark time; "
          f"implied {ws}), tune score {score:.3f}")
    print("Held-out evaluation requires the remaining grid cells and the TPR")
    print("cells at this k; run them before applying section 6.")
    Path("results/final_sweep_selection.json").write_text(json.dumps(
        {"preregistration_commit": "a015427", "outcome": "SELECTED",
         "selected_k": k, "implied_windows_tune": ws,
         "reference_fpr_tune": ref_fpr, "tune_score": score}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
