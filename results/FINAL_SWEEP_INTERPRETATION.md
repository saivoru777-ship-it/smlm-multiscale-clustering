# What the final sweep does and does not establish

Correction to the interpretive wording in commit 941fa9c. The pre-registration
(a015427) and the FAIL outcome are unchanged: selection failed mechanically at
section 5 step 3 and that remains correct as written. What is corrected here is
my own over-reading of it, on three points raised independently after the fact.

## 1. The criteria could never have established nominal calibration

Section 1 asked whether the pipeline is "calibrated on CSR". Section 6 tested
something weaker: FPR <= reference arm + 0.10, with a Clopper-Pearson upper
bound <= 0.40. With the reference arm measuring 0.12, the cap was 0.22. A pass
at, say, 0.21 with an upper bound of 0.39 would have satisfied section 6 while
being four times the nominal 5% level.

So the registered criterion tested **non-inferiority to the test's own
miscalibration**, not calibration. My section 1 and my section 6 asked different
questions and I did not notice.

This does not weaken the FAIL. A criterion too loose to certify a pass, which
the data then failed anyway, makes the negative result stronger rather than
weaker. But no pass was ever available to be reported as "calibrated", and the
question as written was not answerable by the design.

Worse, the question presupposed something false. The reference arm -- the
statistical test on ground-truth molecule positions, the ceiling for any
pipeline -- is itself 0.12 (6/50), and the manuscript's own 200-replicate figure
is 16.0% for the OR rule against a nominal 5%. The test is anti-conservative
before any merging happens. "Is the pipeline calibrated" was therefore the wrong
question from the start. The answerable one is **how much miscalibration the
merging step adds on top of the test's own**, and that is what the grid measures.

## 2. Two claims in 941fa9c are overstated

Clopper-Pearson 95% intervals, 50 replicates:

    reference molecule positions   6/50  0.12  [0.045, 0.243]
    cap (0.22) corresponds to     11/50
    dark 5f window 30f            13/50  0.26  [0.146, 0.403]
    dark 5f window 25f            18/50  0.36  [0.229, 0.508]
    dark 5f window 40f            33/50  0.66  [0.512, 0.788]
    dark 5f window 20f            50/50  1.00  [0.929, 1.000]
    dark 1f window 15f             2/50  0.04  [0.005, 0.137]
    dark 1f window 10f             7/50  0.14  [0.058, 0.267]
    dark 1f window 20f            14/50  0.28  [0.162, 0.425]

**Overstatement A.** I wrote that at dark 5f "no window survives" and that the
safe region "has closed". The decision is correct -- section 5 step 2 filters on
the point estimate, and 0.26 exceeds 0.22. But 0.26 against a cap of 0.22 is 13
runs against 11, and the interval [0.146, 0.403] **contains 0.22**. The claim
that the true FPR at that cell exceeds the cap is not supported at 50
replicates. What is decisive at dark 5f is the failure at the extremes: windows
10, 15 and 20 at 50/50, lower bound 0.929, and window 40 at 33/50, lower bound
0.512. The middle of the range is elevated but underpowered.

**Overstatement B.** I wrote that "even a per-condition oracle choice of window
would miss the criterion" and that "no rule of any form over this window grid
passes". True of the point estimates. Not established as a statement about the
underlying rates, for the same reason.

Also underpowered: the apparent optimum. At dark 1f, 0.04 (w15) and 0.14 (w10)
have overlapping intervals, so the location of the minimum is not resolved,
though 0.04 (w15) and 0.28 (w20) do not overlap, so the surface really is
non-monotone over a 5-frame change. Had selection survived to section 5 step 3,
its objective -- minimise |cell FPR - reference FPR| -- would have been ranking
differences that 50 replicates cannot distinguish. The pass branch of this
pre-registration was underpowered as well as mis-specified.

## 3. The rule required quantities a real experiment cannot supply

The registered rule is `window = k * mean dark time`, and section 5 step 1
filters on the merge ratio against the **true molecule count**. In a real
experiment the mean dark time is at best estimated, and estimating it from the
data is entangled with the merging it is meant to govern; the true molecule
count is **not measurable at all** -- recovering it is the purpose of the
analysis. Step 1 did real work here, discarding dark 5f at windows 10 and 15 for
over-merging, and a user could not have applied it.

So no practitioner-facing recipe was ever obtainable from this design,
irrespective of outcome. The most a pass could have shown is that merge
parameters exist, given oracle knowledge, under which the pipeline is no worse
than the test.

This sharpens the negative result rather than diluting it. **The failure
occurred with oracle access to the dark time and to the true molecule count.** A
real user has neither, so this is an upper bound on what is achievable, and the
upper bound did not pass.

## 4. The defensible statement

Established:

- Under the manuscript's own configuration the pipeline FPR is 1.00 and the
  cause is under-merging, with a merge ratio of 4.89x. Decisive.
- The merge window's effect is two-sided and non-monotone, decisively so at the
  extremes, and the window that performs best does not scale linearly with dark
  time (15f at dark 1f, 30f at dark 5f).
- Merging adds miscalibration beyond the test's own. Clear at the extremes;
  suggestive, not decisive, near the threshold.
- The pre-registered selection failed, mechanically and unambiguously.

Not established:

- That the pipeline is, or is not, calibrated at the nominal 5% level. Never
  tested, and the reference arm is not calibrated either.
- That no safe window exists at dark 5f. Underpowered at the threshold.
- Any rule a practitioner could apply, for the reasons in section 3.
- The location of the optimum at any dark time.

## 5. What would settle it, and whether it can be

Resolving the surface needs intervals narrower than the effects: roughly 200-500
replicates per cell against the +-0.10 widths above. Observed per-cell times at
50 replicates were 1500-8600 s, so 200+ replicates is hours to a day **per
cell**, for 24 cells, single-threaded. That is not feasible on this machine as
the code stands, because `n_workers` in comprehensive_study.py is documented and
assigned but never used.

Being unable to resolve it is itself a legitimate reason to narrow the paper's
claim rather than keep spending compute on it.
