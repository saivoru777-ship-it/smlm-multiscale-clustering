# Open discrepancies after `ed21e52`

**What this file is.** One place recording every known discrepancy between
`manuscript/report.tex` and the files it rests on, as of commit `ed21e52`.
It is a ledger, not a correction: the report is **not** edited in response to
anything below, pending the author's decision on whether the report is
finished, parked, or released.

**Date of this pass:** 2026-12-07. **Commit audited:** `ed21e52`.

**Status vocabulary** (kept distinct deliberately):

- **verified** — I opened the file and confirmed it.
- **not verified** — I checked and the claim does not hold.
- **not checked** — nobody has looked. Unknown stays unknown.

**Sources.** `[GPT]` raised by ChatGPT reading `ed21e52`. `[chk]` by the
checker session. `[self]` raised by me without being asked. `[new]` found in
this pass. No item here was accepted on anyone's word; each was recomputed.

---

## A. Verified defects in the report

### A1. The file the calibration results cite is not in the repository `[GPT]`
**verified.**

`report.tex` cites `results/final/A_fpr.json` four times (lines 182, 187, 230,
391). That path is listed in `.gitignore` (lines 10 and 12 cover
`results/final/A_fpr.json` and `results/quick/A_fpr.json`), so it is not
tracked. A reader cloning the repository cannot open it.

Milder than reported in one respect: the data *is* in the repository. The only
tracked copy is `results_200/A_fpr.json`, and it is byte-identical to both
untracked copies (md5 `a8df87e0bb9908f6599954aee6e1899b` for all three). This
is a path error of four characters' consequence, not missing data.

**To close:** change four citations to `results_200/A_fpr.json`.
**Abstract:** no change.

### A2. Four dark-5 cells meet the registered band, not three — and in fact nineteen `[GPT]`
**verified, and the finding as raised understates it.**

The pre-registered acceptance band on merge ratio is [0.95, 1.10]. Recomputed
from `results/final_sweep_grid.json`, the dark-5 arm has **four** cells inside
it, not the three the report shows:

| window | merge ratio | false positive rate |
|---|---|---|
| 20f | 1.0210 | 1.00 |
| 25f | 0.9880 | 0.36 |
| 30f | 0.9752 | 0.26 |
| 40f | 0.9640 | **0.66** |

Across the whole grid, **19 of 26 cells** sit inside the band, with rates from
**0.04 to 1.00** — a factor of 25 in the endpoint across cells the registered
count criterion cannot separate.

The omitted cell strengthens the section's claim and weakens its presentation.
Within the band the rate is not a monotone function of the merge ratio
(1.021 → 1.00; 0.988 → 0.36; 0.975 → 0.26; 0.964 → 0.66), so the fourth cell
shows the two quantities are not merely loosely coupled but non-monotonically
related. Showing three of four cells, with the excluded one being the one that
breaks monotonicity, is selection — the same objection the report raises
against its own sweep.

**To close:** show all 19 in-band cells, or at minimum all six dark-5 cells.
**Abstract:** the claim survives and gets stronger; the numbers quoted change.

### A3. Size does not imply power across different statistics `[GPT]`
**verified.**

Line 243: "A method that rejects on 16% of cluster-free data will also reject
more often when structure is present." That holds for one statistic as its
threshold is relaxed. It does not hold when comparing three different
statistics: a test can be anti-conservative under the null and less powerful
against a specific alternative, if its null excess lies in a direction the
alternative does not load on.

The sentence is also unnecessary. The paragraph's conclusion — that no
comparison here is at matched false positive rates, and so none is made —
does not depend on it.

**To close:** delete the sentence; keep the conclusion.
**Abstract:** no change. The abstract already makes no comparative claim.

### A4. The 9.0% is attributed in one place and declared undetermined in another `[GPT]`
**verified.**

Line 212: "We did not determine *why* the per-test rate is 9.0%." Line 590:
"The 9.0% was a property of a parametric fit, not of the test's logic."

These conflict, and the second is wrong on its own terms: one of the four
candidate mechanisms the report lists (the exchangeability failure, line 214)
is a property of the mock-scoring construction, not of the parametric fit. So
the attribution excludes a candidate the same section keeps open.

**To close:** line 590 should say the 9.0% is a property of the *p*-value
construction rather than of the statistic's definition — which is defensible
without naming a mechanism — or drop the sentence.
**Abstract:** no change; the abstract does not attribute the 9.0%.

### A5. Neither baseline is permutation-calibrated `[GPT]`
**verified.**

`scripts/run_hdbscan_and_multiscale.py:63-69` fits `BiologicalNullModel` to the
observed points, draws 15 mocks from the fitted model, takes the 95th
percentile of their cluster counts, and thresholds the observed count against
it. `validation/comprehensive_study.py:282-293` does the same for DBSCAN. No
permutation is performed in either.

So Table 2's row label "DBSCAN (count permutation)" (line 238) and the text at
lines 361-362 ("HDBSCAN's own cluster-count permutation calibration") are
wrong in exactly the way the report corrects the "permutation control" label
at line 322.

**This has a second consequence that is worse than the label.** Line 360 keeps
HDBSCAN's rejection on a uniform field as "the one narrow observation that
does not depend on our calibration." It is independent of *our fit*, but the
mechanism is the same class: a null model fitted to the data failed to
reproduce the data's own uniformity, judged against 15 mocks by a percentile
that is interpolated between the two largest. That is not a 5% level test. The
surviving observation is therefore narrower than the report claims.

**To close:** relabel both; restate line 360 as a fitted-null-model failure in
the same class as ours rather than an independent check.
**Abstract:** no change, but §7's one surviving cross-method point weakens.

### A6. The traceability claim is still false `[GPT, chk]`
**verified.**

Line 565: "Every number in this report names the committed file it came from,
at the point of use." Four counts against it:

1. The file named four times is not committed (A1).
2. The Clopper–Pearson intervals in Tables 1 and 2 are computed by the report,
   not read from any file. No file contains them.
3. Section 6 (fingerprints) names no file and makes two substantive claims
   (A7).
4. `results/final/G_multiscale_signatures.json` and
   `results/final/F_biological_cases.json` appear **zero** times in
   `report.tex`, confirmed by grep.

**To close:** state what is traceable and what is derived, rather than
claiming universality. The previous version of this sentence was corrected
once already, in `ed21e52`, and the replacement is false for different
reasons. That is the second failed attempt at the same sentence.
**Abstract:** no change.

### A7. The fingerprint claims are contradicted by the file `[GPT, self]`
**verified, and stronger than raised.** I had this listed as *not checked*. It
is now checked, and §6 does not merely overreach — the file refutes it.

Section 6 (lines 367-371) claims: (i) "the scale at which the
variance-to-mean ratio peaks tracks the dominant structural scale"; (ii) "the
skewness curve separates compact from extended organization at matched
variance."

From `results/final/G_multiscale_signatures.json`:

| condition | scales (nm) | VMR | skewness |
|---|---|---|---|
| synaptic_receptors | 31…499 (10 pts) | 0.75 → 31.78 | 17.07 → 1.09 |
| nuclear_pores | 156, 312, 469 (3 pts) | 1.19 → 3.36 | 22.22 → 6.13 |
| membrane_domains | 78…469 (6 pts) | 0.35 → 6.46 | 4.60 → 2.61 |
| negative_control | 78…469 (6 pts) | 0.30 → 1.00 | 5.57 → 2.61 |

Against claim (i): **the VMR has no interior peak in any of the four
conditions.** It rises monotonically to the largest scale evaluated, including
in the negative control. The "peak" location is `max_nm`, set by the scale
range, not by the structure. The claim as written is unsupported by its own
file.

Against claim (ii): the four conditions were evaluated on **four different
scale grids** (10, 3, 6 and 6 points; only membrane_domains and
negative_control share one), so no two of the three structured conditions can
be compared point for point. Nuclear pores has three scales. Nothing in the
file matches variance, so "at matched variance" describes an operation nobody
performed. And at the one shared scale (78 nm), membrane_domains skewness
(4.60) is *below* the negative control (5.57) — the opposite direction to the
claim.

The file also records no replicate count and no mock comparison: one
realisation per condition.

**To close:** §6 should be cut, not softened. What the file supports is that
the VMR *level* and *slope* differ between conditions on a single realisation
each — which is three sentences, not a section, and needs the grid caveat.
**Abstract:** yes. The abstract's fingerprint sentence cannot stand as written.

### A8. The statistic ran on 5 scales, not 12 `[GPT]`
**verified. This is the most consequential of the eight, and the mechanism is
found.**

Line 133 states "$S = 12$ logarithmically spaced scales." Recomputed across
all 200 datasets in `results_200/A_fpr.json`: the realised count is **5** in
every one, at approximately [78, 156, 234, 312, 469] nm (voxel sizes
[1, 2, 3, 4, 6]). No committed file anywhere realises 12: `G_` has 10, 3, 6
and 6 (A7).

**Mechanism**, `core/multiscale_detector.py:107-109`:

```python
sizes_nm  = np.logspace(np.log10(min_nm), np.log10(max_nm), n_scales)
sizes_vox = np.maximum(1, (sizes_nm / nm_per_vox).astype(int))
sizes_vox = np.unique(sizes_vox)   # remove duplicates from rounding
```

The 12 requested scales are converted to integer voxel box sizes on a 64³ grid
and deduplicated. With a 5 µm ROI, `nm_per_vox` = 78.1, so the seven requested
scales from 20 to 120 nm all truncate to 1 voxel and collapse to one. The
requested grid [20, 26.6, 35.4, 47.1, 62.7, 83.4, 111.0, 147.7, 196.5, 261.5,
348.0, 463.0] nm becomes voxels [1,1,1,1,1,1,1,2,3,4,6] → unique [1,2,3,4,6].

**Consequences beyond the number 12:**

- **The finest realisable scale is 78 nm, not 20 nm.** The grid resolution, not
  the requested range, sets the floor. The report's §9 reasoning about the
  15-20 nm band (line 543) concerns a band this statistic never evaluated.
- The covariance is **5×5, not 12×12** — see A9, which changes §5.
- Across the 200 datasets there are **47 distinct scale grids** (the ROI varies
  with the realisation), so the scales are data-dependent even within one
  experiment.

**To close:** state the realised scales and the collapse mechanism. The
mechanism is itself a result worth reporting: a parameter named `n_scales=12`
that silently delivers 5 is the same class of defect as the rest of this file.
**Abstract:** yes, if the abstract names the scale count or range.

---

## B. Found in this pass, nobody asked

### B1. `M = 20` is misattributed, and it came from a function-signature default `[new]`
**verified. This is a repeat of the mechanism the report itself identifies as
its lesson.**

Three different mock counts were used in the three experiments the report
tabulates, and the report names one:

| experiment | source | M |
|---|---|---|
| A, 200-dataset calibration (Tables 1, 2) | `var_mock_curves` length in `results_200/A_fpr.json` | **50** |
| Pre-registered sweep (Table 4) | `N_MOCKS = 20`, `scripts/final_sweep_grid.py:44`, recorded in the grid JSON's `settings` | **20** |
| Semi-synthetic conditions (Table 5) | `n_mocks=15`, `scripts/run_experiments.py:75-90`; HDBSCAN likewise 15 | **15** |

`M = 20` is real — for the sweep. But the report uses it twice inside the
calibration discussion, which is about the experiment that used 50:

- Line 218 lists "an $S \times S$ covariance estimated from $M = 20$ mocks" as
  a candidate mechanism for the 9.0%. The realised value is a 5×5 covariance
  from 50 mocks.
- Lines 250-252 instantiate the resolution floor at $M = 20$ → 0.0476 and
  conclude a Šidák threshold of 0.0253 is unreachable. At M = 50 the floor is
  1/51 = **0.0196**, and 0.0253 *is* reachable. The general statement is
  correct; its instantiation is from the wrong experiment.

**Where `M = 20` actually comes from in the calibration context:**
`validation/comprehensive_study.py:180` is `n_mocks: int = 20` — the
**signature default** of `_run_pipeline`. Experiment A never uses it; it passes
`n_mocks=self._n_mocks()`, and `_n_mocks(full=50, min_mocks=15)` returns 50.

This is the second number in this report read off a signature default in this
file instead of the output, after the withdrawn power table
(`_n_reps(20) → max(3, 20//10) = 3`). I diagnosed that mechanism, wrote it into
the discussion as the report's methodological lesson (line 596), and left two
more instances of it in the same document.

**It also corrects something I told the orchestrator on Dec 5.** I said the
resolution floor at M = 20 made the Šidák threshold unreachable and used that
to withdraw the one-line repair. The withdrawal was correct on the
exchangeability ground, which was ChatGPT's primary point. The resolution-floor
half of that argument does not apply to the 200-dataset experiment.

**To close:** name M per experiment; move or re-instantiate the floor
paragraph.
**Abstract:** no change unless it names M.

### B2. I withdraw the condition-number candidate I offered last turn `[new, self]`
**not verified — my own claim, and it does not hold.**

Last turn I reported `condition_number` = 443,935 and offered it as a fifth
unlisted candidate mechanism for the 9.0%. Recomputed over all 200 datasets in
the calibration experiment: condition numbers run **274.7 to 1483.8, median
532.4**. The 443,935 figure is from a different dataset (an experimental NPC
STORM run), not from the experiment that produced the 9.0%.

Combined with B1 and A8, candidate mechanism 4 in §5 is weaker than the report
implies for this experiment, not stronger: the covariance is 5-dimensional
estimated from 50 mocks, and the exchangeability asymmetry is 50-versus-49
rather than 20-versus-19.

**To close:** nothing in the report to change. This corrects the record of what
I told the orchestrator.

### B3. Everything tracked in `results/final/` is the quick run `[new]`
**verified.**

Of the eight experiment files in `results/final/`, six are tracked
(B, C, D, E, G, H) and each is **byte-identical by md5** to its
`results/quick/` counterpart. The two that are *not* identical —
`A_fpr.json` and `F_biological_cases.json` — are the only two excluded by
`.gitignore`.

So for every file a reader can check out, `results/final/` is a copy of the
quick run. The directory name asserts a provenance the contents do not carry,
and this is the same root cause as the withdrawn power table: quick-mode
replicate reduction (`_n_reps`) presented as a full run.

`F_biological_cases.json` differs between quick and final (md5
`1ee1474e…` vs `b91dbf6d…`, 2,882,566 vs 2,789,309 bytes). Both are untracked
and neither is cited. Why they differ is **not checked**.

**To close:** this is a repository-layout problem, not a report problem. The
report cites `results/final/` paths for B, C, H; those files are the quick run
and the report should say so wherever it quotes their replicate counts.
**Abstract:** no change.

### B4. The two statistics' dependence is measurable, and now measured `[new]`
**verified.** Offered because the report argues this abstractly.

From the 200 null datasets: variance rejects 18, skewness rejects 18, the OR
rejects **32**. So only **4** datasets reject on both, against 1.6 expected
under independence (200 × 0.09²). The realised OR rate, 0.160, sits below the
independence prediction 1 − (1 − 0.09)² = 0.1719.

The report argues correctly that 0.0975 is not the rule's level because the
components are neither independent nor valid at α. These numbers are the
measured version of the first half of that argument, and they are mildly in
the report's favour: the dependence is real but weak, so the OR rate is close
to, and slightly below, what independence would give.

**To close:** optional. It is one sentence that replaces an abstract argument
with a measurement.
**Abstract:** no, but it is the strongest available support for the sentence
the abstract already makes about the OR rate.

### B5. Pattern: "permutation" has been wrong at every occurrence `[new]`
Not a separate defect; recorded because the pattern is the point.

Three independent instances, each found by a different reviewer in a different
week: the `_corrected_chi2_pvalue` docstring (a "permutation-calibrated
F-test", corrected `3f175fa`); the "Permutation control" dataset label (a
fresh uniform draw, corrected `ed21e52`); and the baselines' "count
permutation" calibration (A5, still open). In this repository the word has
never once described a permutation.

With A8 (`n_scales=12` delivering 5) and B1/B3 (defaults and directory names
asserting provenance the data lacks), the recurring failure class the report
names in its discussion now has **eight** instances, and three of them were
introduced or missed *after* the class was identified and written up.

---

## C. Open, awaiting the author's decision — not defects

- `manuscript/manuscript.tex` still claims "calibrated" at lines 529, 825, 847,
  861, 1075, plus `manuscript/captions.md:8` and the abstract's unmeasured
  "reduces the anti-conservatism" (line 46); and still states unsupported
  replicate counts at 711, 717, 742, 761, 771. Untouched by design — the
  authorised scope covered lines 875 and 886 only. Recoverable at tag
  `manuscript-v1-full-paper`.
- `manuscript_build/` is a stale pre-correction snapshot. My recommendation is
  `git rm -r manuscript_build/`; parked pending his answer.
- Whether to add `fig2_fpr_sensitivity.pdf` and `fig6_signatures.pdf` to the
  report. Note that fig6 is the figure for §6, which A7 says should be cut.
- Whether the report is released at all. ChatGPT's recommendation, relayed
  2026-12-07, is to keep it as an unfinished technical record, not release it,
  and defer final review until after finals on 2026-12-17.

## D. Not checked by anyone

- Whether the bounding box used for mock generation introduces an edge-effect
  asymmetry between the real and mock statistics. Raised by me on Dec 6;
  still **not checked**, and it is a fifth candidate mechanism for the 9.0%
  that §5 does not list.
- Why `F_biological_cases.json` differs between `quick/` and `final/` (B3).
- Whether the blinking-correction literature already addresses downstream test
  error rates. Two papers identified (fluorophore blinking and cluster
  detection in PALM, 2020; a pairwise-distance correction for blinking
  artifacts, 2021). Neither has been read. The report's §9 generalisation
  cannot be called novel until they are.
- Whether the signature-default and quick-mode-provenance failure classes
  (B1, B3) appear in `microns-explorer` or `dendritic-regime-coupling`, both of
  which have manuscripts with replicate-bearing tables. Not looked at; not
  starting without his word.
- Experiments C, D and E are cited (line 303) but never tabulated or audited,
  and ran at 3 replicates via `_n_reps` in quick mode.

---

## Summary

Eight findings raised against `ed21e52`; **eight verified**. Three understate
the problem (A2, A7, A8), one overstates it (A1 — the data is present, under
another path), and one of my own claims from the previous turn is withdrawn
(B2). Two of the four items I had flagged as unchecked are now checked, and
both turned out to be defects rather than gaps (A7, A8).

Nothing in `manuscript/report.tex` has been changed in response to this file.
