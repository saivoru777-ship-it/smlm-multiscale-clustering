# What the p-value function actually guarantees

Read from `validation/comprehensive_study.py:71-158` and the committed results.
No new runs. Prompted by questions about whether the endpoint's calibration
claims are supported.

## What the code does

1. Estimate mock mean and covariance from `n_mocks` null patterns (20 here).
2. Shrink: `C = (1-0.1)*Chat + 0.1*diag(Chat)`, then `+ 1e-10 * I`.
3. Real statistic `T = (x - mean)' inv(C) (x - mean)`.
4. Leave-one-out: for each mock i, recompute mean and shrunk covariance from the
   other n-1 and form `T_i`.
5. Method of moments on {T_i}: `scale = var/(2*mean)`, `dof = 2*mean^2/var`,
   floored at 1.
6. `p = 1 - chi2.cdf(T/scale, dof)`.
7. A true permutation p-value, `(#{T_i >= T} + 1)/(n+1)`, exists **only** in the
   `else` branch, reached when `null_var <= 0 or null_mean <= 0`, i.e. in
   practice never.

## The docstring describes something that is not implemented

Line 73 calls it a "permutation-calibrated F-distribution" and line 79 claims
"Hotelling T^2 scaling ... Converts chi2 to an F-statistic: F ~ F(p, n-p)".
There is no F-distribution in the function; `grep` for `stats.f` and
`Hotelling` finds the phrase only in that comment. The implemented method is a
two-moment scaled-chi-squared fit. Line 85's "well-calibrated p-values even with
10-20 mocks" is an assertion, not a derivation.

## What guarantee it provides: approximate, not exact

No exact guarantee. Validity would need, at least:

- **Exchangeability of T with {T_i}.** It fails by construction: `T` compares an
  out-of-sample point against an n-mock reference, each `T_i` compares a point
  against an (n-1)-mock reference. Different reference sizes, so different null
  distributions. This mismatch alone should bias the test *conservative*, since
  {T_i} carries more reference noise.
- **The null of T being close to a scaled chi-squared.** A plug-in Mahalanobis
  form with an estimated covariance has a heavier right tail than chi-squared
  (the Hotelling/F shape the docstring names but does not use). A two-moment
  chi-squared fit therefore **understates the right tail**, which pushes
  p-values down -- anti-conservative.
- **`scale` and `dof` being known.** They are estimated from ~20 leave-one-out
  values and their sampling error is not propagated into `p` at all. Also
  anti-conservative.
- **An adequately conditioned covariance.** Here it is 12x12 from 20 mocks.
  Shrinkage at 0.1 is carrying that, and `dof = max(1, ...)` is a silent clamp.

## The individual-test rate is a separate fact from the OR-rule rate

Clopper-Pearson, from the manuscript's 200 replicates:

    per-test            18/200  0.090  CI [0.054, 0.139]   excludes 0.05
    OR rule             32/200  0.160  CI [0.112, 0.218]   consistent with
                                        1-(1-0.09)^2 = 0.172
    Sidak-corrected     17/200  0.085  CI [0.050, 0.133]   excludes 0.05

Correlation between the variance and skewness statistics explains the combined
rate **given** the per-test rate. It does not explain the per-test rate. Those
are two different facts and only the first is accounted for in the manuscript.
And the Sidak-corrected global rate also excludes 0.05, so the correction does
not recover nominal global calibration either.

Which of the four mechanisms above produces the 0.090 is **not determined by
anything in this repository**. Attributing it would need an experiment that has
not been run, and is not run here.

## A self-contradiction in the manuscript

`manuscript/manuscript.tex:875` opens the Strengths section:

> The method provides calibrated per-test $p$-values (9.0\% FPR at
> $\alpha = 0.05$ from 200 null datasets, compared to the nominal 5\%)

The parenthesis contradicts the claim it supports. The same section closes at
line 886 with "the value of methods that produce natively calibrated statistical
outputs", which is the paper's stated differentiator. This is the same class of
error already fixed in the abstract at 1da2ce9 and 5e7dac0; I did not check the
Strengths section then.

## What remains defensible about the test on known molecule positions

Defensible: the measured rejection rates above, as measurements; power (TPR 1.0
across the tested geometries, and 1.00 at f_clust 0.15 over 50 replicates in
`final_sweep_grid.json`); and the relative comparisons, including detecting
composites that HDBSCAN misses, which are comparative and not calibration
claims.

Not defensible: "provides calibrated per-test p-values"; "natively calibrated
statistical outputs" as a differentiator; "well-calibrated even with 10-20
mocks"; "permutation-calibrated F-distribution"; and any claim of exactness or
of a permutation guarantee.

## One candidate repair, noted and not implemented

The exact-style permutation p-value is already written, in the dead `else`
branch. With `n_mocks = 20` its smallest attainable value is 1/21 = 0.0476, so
rejection at alpha = 0.05 requires the real statistic to exceed all 20 mock
statistics, which under exchangeability happens with probability 0.0476 -- at or
just under nominal. Using it unconditionally is a one-line change and is the
obvious first thing to try. It would still not be exact, because of the
reference-size mismatch above, and it would likely be conservative. **Not
changed here.** It alters the paper's central statistic and needs the author's
decision.

## Correction to my own earlier wording

I described the oracle-assisted failure as "an upper bound on what anyone could
achieve". That overstates it. One restricted selection procedure, which happened
to have access to ground truth, failed. That bounds *that procedure*, not the
space of all procedures. The defensible statement is narrower: oracle access to
the dark time and the true molecule count did not rescue this procedure, so the
failure cannot be blamed on those quantities being unavailable.
