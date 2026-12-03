# Pre-registration — final merge-parameter sweep

Written and committed **before the sweep was run**. Author's approval covers this
one sweep; its result decides between a narrower paper and an archived one.

Commit of this file is the record. Nothing below may be changed after the first
result is read. If any of it turns out to be badly specified, the sweep is void
and must be re-registered and re-run, not patched.

## 1. Question

Does there exist a merge-parameter rule under which the full pipeline (blinking
simulation -> blinking correction -> multiscale test) is calibrated on CSR, on
conditions the rule was **not** selected on?

Background: `results/pipeline_fpr_diagnosis.json` and
`results/pipeline_fpr_window_sweep.json` showed the pipeline FPR is driven by
merge accuracy in both directions and is **not monotone** in the merge window.
Under-merging leaves ~15-20 nm mini-clusters (FPR 1.00, p_var 0.000);
over-merging fuses molecules (FPR 0.80 and 0.40, p_var 0.058 and 0.157). Those
sweeps are explicitly **not** evidence of a usable rule: 10-15 reps per cell and
a 5/20/50 window spacing are too coarse to locate a safe region or its edges.

## 2. Primary endpoint

`ms_detected` from `_run_pipeline` — the OR rule over the variance and skewness
statistics at alpha = 0.05 — on CSR (`f_clust = 0`). The FPR of a cell is the
fraction of its replicates with `ms_detected` true. 95% intervals are
Clopper-Pearson.

Secondary, recorded for every cell: mean `ms_p_variance`, mean
`ms_p_skewness`, and the merge ratio (points after merging / true molecule
count).

## 3. Reference arm, measured in this same sweep

A molecule-positions arm (`use_molecule_positions=True`), at the same replicate
count, on both seed sets. This is the ceiling: the pipeline cannot be better
calibrated than the test itself. The criterion in section 6 is stated relative
to **this** arm, not to the manuscript's historical 9.0% / 16.0% figures, which
were measured under a different configuration.

## 4. Grid, and the split — fixed now, before any result is seen

Fixed, not tuned: `r_lateral` = 75 nm, `r_axial` = 2 * `r_lateral`,
n_molecules = 5000, n_mocks = 20, n_frames = 500, n_blinks_mean = 5,
sigma_xy = 15 nm, sigma_z = 35 nm, ROI = 5000 nm cube, alpha = 0.05,
50 replicates per cell.

Merge windows swept: `max_dark_frames` in {10, 15, 20, 25, 30, 40}.

- **TUNE conditions**: mean dark time in {1, 5} frames. Replicate seeds 1000-1049.
- **HELD-OUT conditions**: mean dark time in {3, 10} frames. Replicate seeds
  5000-5049. **Disjoint from TUNE.**

The selected rule is chosen using TUNE rows only. HELD-OUT rows exist solely to
evaluate it once.

## 5. Selection procedure — the rule's form is fixed now

The rule has exactly one free parameter. Its form is fixed in advance as

    max_dark_frames = k * (mean dark time)

with k chosen from the TUNE rows only, by this objective, applied in this order:

1. Discard any (dark, window) TUNE cell whose merge ratio falls outside
   [0.95, 1.10]. (Both failure directions are already known to live outside it.)
2. Discard any surviving cell whose FPR point estimate exceeds the
   molecule-positions reference arm's FPR point estimate by more than 0.10.
3. Among the k values whose implied window survives at **both** TUNE dark times,
   choose the k minimizing the mean absolute difference between cell FPR and the
   reference arm's FPR.
4. Ties broken toward the smaller k.

Implied windows are rounded to the nearest swept window value. If no k survives
steps 1-3 at both TUNE dark times, selection **fails** and section 7 applies.

## 6. Success criterion — fixed now

The selected k passes only if, on the HELD-OUT dark times {3, 10} with the
disjoint seed set, at both of them:

- FPR point estimate <= reference arm FPR + 0.10, **and**
- Clopper-Pearson 95% upper bound on FPR <= 0.40, **and**
- merge ratio within [0.95, 1.10], **and**
- TPR >= 0.90 at `f_clust = 0.15` (one cell per held-out dark time, same seeds).

All four, at both held-out dark times. Anything less is a failure.

## 7. Stopping rule

The sweep runs **once**. The selected k is evaluated **once** on HELD-OUT.

Explicitly forbidden after any result is read: re-selecting k, adding or removing
grid cells, changing alpha, changing the rule's functional form, changing the
replicate count, changing any threshold in sections 5 or 6, or running a further
sweep to rescue a failure. Any of those voids the result.

On **pass**: the pipeline is calibrated under a rule that generalized to
conditions it was not selected on. The manuscript's explanation of its 100%
pipeline FPR is then rewritten as a measured parameter-matching requirement.

On **fail**: there is no demonstrated rule. The honest readings are then (a)
narrow the paper to the statistical test on pre-merged molecule positions, with
the pipeline miscalibration reported as a measured negative result and the
operating region stated as unknown, or (b) archive. **Which of those is the
author's decision, not mine.** I will say which the data supports and stop.

## 8. Reporting commitment

Every cell of both splits is committed as raw JSON regardless of outcome, with
this file's commit hash recorded alongside. A failure is reported as
prominently, and in as much detail, as a pass. The selected k is reported even
if selection failed at step 3, together with which step failed.
