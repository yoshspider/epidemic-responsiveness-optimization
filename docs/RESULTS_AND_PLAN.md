# Results and remaining plan

Status as of 2026-12-07. Every number here is reproducible from `outputs/`;
the module and output directory are named for each result.

## Headline

The project set out to ask whether county-level behavioral information improves
epidemic budget allocation. It does, barely, and not distinguishably. What
actually matters is **allocation resolution**, not behavioral information:

| Resolution being tested | Worth (infections) | State-clustered p |
|---|---:|---:|
| **Action** — county vs state budget | **322,762–456,511** | **<1e-04** |
| Belief — state vs *true* county responsiveness | 139,736 | <1e-04 |
| Belief — flat vs state responsiveness | 57,883–83,984 | 0.18–0.33 |
| Model — county vs state SIR | 6,350–6,389 (bounded <62k) | 0.82–0.85 |
| **Belief — state vs *predicted* county responsiveness** | **5,489 (bounded <43k)** | **0.81** |

The small effects are **bounded loosely, not shown to be zero** — see the
equivalence section. Quote them as upper bounds.

Note the two belief rows carefully: **true** county responsiveness beyond the
state mean is worth 139,736 infections and is highly significant, but the
obtainable ridge predictor recovers only 5,489 of that — **3.9%** — and that
recovery is indistinguishable from zero. These are different claims and the
paper must not merge them.

**Stage 2 and Stage 3 revise this table in three ways; read it with them.**

1. The action row is **not a metapopulation result**. It survives with the
   mobility network switched off (−260,182 at m = 0, p = 1e-04), so it is a
   *within-unit targeting* result: the budget's value comes from concentrating
   dose on high-hazard counties, which state-level allocation cannot express
   whether or not counties are coupled. It holds in 10 of 12 specification
   cells, is 31% *larger* under the more defensible `both_ends` mechanism, and
   attenuates to unresolvable as the epidemic saturates (R0 = 2.0).
2. The oracle belief row is a **transform artifact**. It is significant in
   every cell using the percentile-rank surface and null in every cell using
   the raw masking fraction (−298, p = 0.96, bounded under 9,576) or its logit
   (+17,658, p = 0.22). Percentile rank manufactures uniform dispersion the
   data do not contain. Do **not** write that the responsiveness channel is
   real and valuable; it is an artifact of a default choice.
3. The predicted-responsiveness row is **null in 12 of 12 cells** (p 0.65 to
   0.98). There is no specification in which the predictor beats a 51-number
   state lookup table.

> A planner that knows nothing about county responsiveness but can allocate at
> county resolution beats a planner that knows every county's true
> responsiveness but must allocate at state resolution, by 456,511 infections —
> 2.3x the entire oracle advantage.

County-level data matters enormously, but for the *epidemic state*, not for
*responsiveness*. The behavioral signal the project was built to estimate is
worth about 1.7% of what the allocation freedom itself is worth — and under a
monotone reparameterization of the same proxy, worth nothing measurable at
all.

## What has been run

### Phase 0 — budget cache and reproducibility (done)

- `budget_for_target` caches the brentq dose search in `outputs/dose_cache.json`.
  Dose at the 3.5M target: **0.10712465128295336**.
- Fixed: the cache key was raw JSON, so `3500000` and `3500000.0` hashed
  differently and silently re-ran the eight-solve search. `_cache_key` now
  normalizes numeric types.
- Convergence: on synthetic geography at full scale, evaluation 60 captures
  100.0% of the gain reached by evaluation 213. `converged=False` is cosmetic —
  L-BFGS-B stops on its iteration cap because `ftol=1e-10` is unreachable for a
  loss of magnitude 1.4e7. **Not** evidence of a premature stop.

### Phase 1 — controls and inference (done, then redone cold)

`outputs/phase1_paired_tests`, `outputs/phase1_clustered`,
`outputs/phase2_cold_baseline`

Seven pre-specified tests per contrast in `epidemic/paired_tests.py`, ordered by
weakening assumptions, all reported rather than selected after the fact. The
exact sign-flip test is design-based: its validity comes from the common random
numbers, not from a model of the outcome.

Cold-start arm table (the one to quote):

| Arm | Mean infections | Gain | % | % of oracle |
|---|---:|---:|---:|---:|
| Epidemic only | 3,499,661 | — | — | — |
| State mean | 3,441,779 | 57,883 | 1.654% | 29.3% |
| County predictor | 3,436,290 | 63,372 | 1.811% | 32.1% |
| Oracle | 3,302,043 | 197,619 | 5.647% | 100% |

- **91.3%** of the predictor's gain is matched by a 51-number state lookup
  table. The county-resolution increment is 5,489 infections (0.157% of
  baseline, 2.8% of the oracle gap) at state-clustered **p = 0.814**. This is a
  statement about *outcomes*, not about the predictor's information content:
  Phase 3 shows the predictor does carry real within-state signal, which simply
  does not convert into allocation gains.
- Ridge predictor: r = 0.683 population-weighted (0.478 unweighted) against
  masking ranks out-of-state, sd 0.190 against the truth's 0.233 — it recovers
  81% of the target's spread by SD, and retains 84.8% of its correlation after
  state means are removed. The weighted figure is the relevant one because the
  budget is population-weighted and the predictor is better in large counties.
- Scrambled proxy (20 seeds, alignment 0): **all 20 worse** than epidemic-only
  by 203k–265k infections, mean −228,187 (−6.5%), zero overlap with any
  informed arm. A misaligned proxy actively harms, so none of the measured
  benefit is the mechanical effect of spreading a heterogeneous dose.

**The clustering is the methodological contribution.** At the draw level every
contrast reads p = 3.05e-05 — the floor for 16 same-signed draws. Anyone who
runs only the paired t-test sees overwhelming significance everywhere and
concludes the predictor works. State-level clustering is what separates the
arms, and the dividing line is not effect size but whether the information
being tested is obtainable at all.

| Contrast | Draw-level p | State-clustered p |
|---|---:|---:|
| State mean vs epidemic-only | 3.05e-05 | 0.180 |
| County predictor vs epidemic-only | 3.05e-05 | 0.069 |
| Predictor vs state mean | 3.05e-05 | 0.814 |
| Oracle vs epidemic-only | 3.05e-05 | <1e-04 |

### Optimizer stability (done)

`outputs/phase1_optimizer_stability`

The published 1.27% is **not reproducible and is understated**. Across dose,
iteration budget, and warm/cold start the predictor's gain spans
**1.21%–1.82% — a 0.61 pp spread, half the effect size.**

- The dose was a red herring: 1.5e-6 of dose moves the gain 0.03 pp.
- **Warm-starting from the epidemic-only schedule costs 0.6 pp.** L-BFGS-B gets
  trapped near the baseline schedule; relative L1 distance between cold and warm
  schedules is 17–19%, so these are genuinely different allocations.
- Cold starts raise every arm, in rough proportion to how far its optimum sits
  from the baseline — which is why the *gaps between arms shrank*: the state
  mean recovered more than the predictor did.
- **Open:** `cached/60/warm` gave 1.455% in Phase 1 and 1.211% in the sweep,
  with byte-identical baselines. Unexplained; `svi_features` or the GroupKFold
  fold assignment is the first place to look. Moot for results (cold is now
  standard) but it is a reproducibility defect.

### Phase 2 — belief vs action vs model resolution (done)

`outputs/phase2_state_resolution`, `epidemic/state_resolution.py`

Three separate questions that the original plan collapsed into one:

    belief   which counties the planner believes are responsive
    action   at what granularity the budget can be differentiated
    model    at what granularity the epidemic is simulated

Results in the table at the top. Two supporting findings:

- **The state-level SIR is epidemiologically faithful.** Refit against the same
  weekly national targets, β agrees with the county model to within 1.3% (max,
  in week 1; most weeks to four decimals). Aggregation costs 6,350 and 6,389
  infections in two independent contrasts, but both are bounded only below
  ~50,000–62,000 once states are the inferential unit, so the defensible claim
  is "below ~50,000", not "about 6,400". The state model is a fine *epidemic*
  model and a terrible *planning* model, and only because of the action
  constraint it imposes.
- **The belief increment is invariant to action resolution**: county-truth over
  state-mean belief buys 5,489 infections at county actions (p = 0.814) and
  5,988 at state actions (p = 0.764). Two independent measurements of the same
  quantity, both ~5,500–6,000, both far from significance — and both bounded
  only below ~37,000–43,000. The agreement between the two is reassuring about
  the point estimate; it does not narrow the interval.

Fixed in this pass: county mobility matrices are destination-row-normalized, so
the previous unweighted `A @ M @ A.T` aggregation gave a 169-person county the
same influence on its state's inflow profile as a 4.7-million-person one. The
weighted form `diag(1/n_state) @ (A @ diag(n_county)) @ M @ A.T` is
self-normalizing (rows sum to 1.000000 exactly). Also fixed: the `mean`/`truth`
arm suffixes meant different things across the two arm families, confounding two
contrasts; arms are now `(belief, action, model)` triples and every contrast
varies exactly one factor.

### Stage 0 — transform check (done, rule NOT triggered)

`outputs/stage01_falsification/stage0_transform_icc.csv`

| Transform | ICC | 95% CI (states resampled) |
|---|---:|---|
| Raw fraction | 0.5630 | [0.4751, 0.6455] |
| Logit | 0.5938 | [0.4943, 0.6768] |
| Percentile rank | 0.5629 | [0.4734, 0.6471] |

The raw-fraction ICC lies inside the rank ICC's interval, so the percentile
transform is **not** manufacturing the between-state structure. The concern was
unfounded; the mechanism argument holds on the raw variable. Raw masking has
real spread (mean 0.776, sd 0.111, range 0.349–0.994), so the transform was not
concealing a degenerate distribution. Ranks remain primary, raw as sensitivity.

### Stage 1 — falsification test (done, falsified branch)

`outputs/stage01_falsification`

Masking predicts realized county transmission **between** states and not
**within** them. Pooled: slope −0.346 [−0.590, −0.083] on raw masking against
the model-consistent transmission deviation. With state fixed effects: −0.124
[−0.373, +0.123]. Null in all six fixed-effects specifications across two
outcome measures and two transforms. Since masking's ICC is 0.563, the pooled
association is driven by exactly the between-state variation that is confounded
with state policy, climate, demography, and epidemic timing. Pre-registration
designates this the falsified branch and forbids reporting the pooled
association as support.

Against the model's own benchmark of a 10.2% hazard reduction across the full
responsiveness range, the within-state bounds are **[−7.5%, +0.9%]** (Cori R,
ranks) and **[−8.6%, +7.6%]** (theta at m = 0). Both exclude an association as
large as the model assumes.

**Three caveats keep this a strong negative rather than a decisive one.**

1. theta at the production mobility share bounds only to [−24.0%, +8.0%] — too
   wide to exclude the benchmark. That arm is underpowered, not falsifying.
2. The two independent transmission estimators agree only weakly: Spearman
   rho = 0.259 between theta and log Cori R. Sign agrees, rank ordering agrees
   loosely, so at least one is noise-dominated. **County-level transmission
   heterogeneity cannot be reliably estimated from county case reports**, which
   means the validation target for any county-level proxy is itself poorly
   measured — an obstruction independent of masking.
3. theta is entangled with the unidentified mobility share: its SD is 0.279 at
   m = 0.431 against 0.152 at m = 0, and its ICC swings 0.212 to 0.433. This
   raises Stage 2's priority.

**Closure.** Bound: within-state association confined to roughly ±8% of log
transmission across the whole masking range, against the 10.2% required.
Binding: ICC 0.563 puts most variation between states where it is confounded,
G = 51 caps inference, and the outcome is weakly measured. Required instead:
within-state behavioral variation over time *and* genuine intervention dose
variation. CTIS supplies the first from 2020-09-08 — after the July
cross-section — and none of the second. Per Amendment 1 the optimizer consumes
a response *slope*, which no observational series without dose variation can
identify; the required design is a staggered or randomized rollout with
concurrent behavioral measurement, which does not exist in this record.

The proxy path is therefore closed by two independent arguments: it fails the
necessary condition within states, and the sufficient condition is structurally
unidentifiable.

### Stage 2 — is the metapopulation coupling identified? (done, strengthening branch)

`outputs/stage2_mobility`

**Part A: identification. The coupling is not identified.** Beta is refit at
each share on calibration weeks 1–8 and scored on held-out weeks 9–12. The
profile is almost flat: holdout RMSE 2.4415 at m = 0, minimum 2.4184 at
m = 0.25, 2.4493 at m = 0.60 — a 1.3% spread across the entire grid. Fitted
transmission totals barely move (0.1384–0.1392), because beta and the coupling
trade off almost exactly.

A profile is not a test, so the comparison was run properly: per-county
held-out squared Anscombe loss, differenced within county between two fitted
models, population-weighted, with the 51 states resampled as clusters (4,000
replicates).

| Comparison | Loss difference | 95% CI | p | RMSE gap |
|---|---|---|---|---|
| m = 0 vs m = 0.248 (best fit) | +0.975 | [+0.014, +2.064] | 0.045 | +1.33% |
| m = 0 vs m = 0.4314 (production) | +0.846 | [−0.550, +2.389] | **0.297** | +1.15% |
| m = 0.248 vs m = 0.4314 | −0.128 | [−0.601, +0.339] | 0.614 | −0.18% |

The pre-registered primary comparison is the second row, and it fails: **the
held-out data cannot distinguish the production mobility share from no
coupling at all.** The best-fit share beats zero only marginally (p = 0.045,
which would not survive correction for three comparisons), and it is
indistinguishable from the production value. The joint fit gives
m̂ = 0.2481 with CI [0.2121, 0.2898], which excludes zero — but that interval
conditions on the metapopulation form being correct, whereas the predictive
test does not, and the predictive test is the one that answers "do these data
support coupling at all".

The decision rule fires: **spatial claims must be reported across the whole
interval, not at the production value.** The production share 0.4314 is also
outside the joint CI, so the published experiments ran at a coupling the
calibration does not support — it came from the worse-fitting of two
calibration families.

**Part B: does the Phase 2 result depend on it? No — this is the
strengthening branch.** Each share gets its own refit beta and its own
epidemic-only baseline; dose is held at 0.10712.

| m | Action, state belief | Action, county belief | Belief: oracle − state mean |
|---|---|---|---|
| 0.0 | −260,182 (p = 1e-04) | −315,623 (p = 1e-04) | +60,215 (p = 0.022) |
| 0.15 | −232,419 (p = 1e-04) | −316,980 (p = 1e-04) | +89,469 (p = 1e-04) |
| 0.248 | −251,648 (p = 1e-04) | −358,741 (p = 1e-04) | +112,759 (p = 1e-04) |
| 0.4314 | −323,177 (p = 1e-04) | −456,699 (p = 1e-04) | +139,213 (p = 1e-04) |

All p-values are the 51-cluster state sign-flip randomization; 1e-04 is its
floor at 10,000 replicates. The action penalty keeps its sign and its
clustered significance at **every** share including m = 0, and every estimate
clears the ~40,000 power envelope by a factor of 6 or more.

**This changes what the result is a result about.** The penalty survives with
the mobility network switched off entirely, so it is not a metapopulation
phenomenon and must not be written as one. At m = 0 the counties are 3,133
independent SIR systems sharing one budget, and coarsening the allocation to
51 state-constant per-capita levels still costs 5.6% of baseline infections.
The finding is **within-unit targeting**: the budget's value comes from
concentrating dose on high-hazard counties, and state-level allocation cannot
express that concentration regardless of whether counties are coupled. That is
a more robust claim than the original, and a less exciting one.

**The belief channel, by contrast, is coupling-dependent.** The oracle
increment falls from 139,213 to 60,215 (a 57% drop) and from 5.71% to 3.48% of
baseline as coupling goes to zero. So **39–57% of the value the paper
attributes to knowing county responsiveness is an artifact of a parameter the
held-out data do not support**, while the action penalty loses only 20%. The
two channels have opposite robustness profiles, and the paper currently
features the fragile one.

The obtainable belief increment (`county_predictor` − `state_mean`) stays null
at every share, so nothing here rescues the proxy path.

### Stage 3 — specification robustness (done, 12/12 cells; regime-dependent positive for action, transform artifact for belief)

`outputs/stage3_specification`

Twelve cells, one factor at a time from the base case plus two corners. Each
cell refits beta for its mobility share, rescales for its regime, rebuilds
initial conditions for its ascertainment multiplier and the responsiveness
surface for its transform, then solves five arms cold and simulates 16 paired
draws with common random numbers. Dose is fixed at 0.10712 throughout and each
contrast is taken against that cell's own `epidemic_only` baseline. Per
Amendment 2 the binding criterion is sign plus state-clustered significance.

**Action resolution: holds in 10 of 12 cells.** Both failures are the R0 = 2.0
cells and nothing else.

| Cell | Action penalty | State p | Equivalence bound |
|---|---:|---:|---:|
| `base_m0` | −260,182 | 0.0001 | 325,395 |
| `both_ends_m0` (identity, see Amendment 3) | −260,182 | 0.0001 | 325,395 |
| `base_m0.4314` | −323,177 | 0.0001 | 400,158 |
| `both_ends_m0.4314` | **−422,215** | 0.0001 | 528,401 |
| `r0_peak_1.5_m0` | −503,473 | 0.0001 | 633,324 |
| `r0_peak_2.0_m0` | −1,065,386 | **0.1717** | 2,296,423 |
| `ascertainment_3x_m0` | −431,796 | 0.0001 | 558,569 |
| `ascertainment_5x_m0` | −515,330 | 0.0001 | 636,236 |
| `raw_fraction_m0` | −268,845 | 0.0001 | 339,676 |
| `logit_m0` | −300,712 | 0.0001 | 389,656 |
| `corner_both_ends_r0_2.0_asc5_m0` | −1,754,890 | **0.5533** | 5,602,162 |
| `corner_both_ends_r0_1.5_raw_asc3_m0.4314` | −2,402,252 | 0.0001 | 3,029,761 |

Neither terminal condition fires:

- **`both_ends` strengthens it.** −422,215 against −323,177 for `recipient` at
  the same share, a ratio of 1.31. Quadratic-in-dose protection creates
  increasing returns to concentration, which is precisely what state-level
  allocation cannot express. At m = 0 the two mechanisms are the same function
  (Amendment 3), so that cell is an implementation check and passed exactly.
- **Inside the Stage 2 identified interval it holds.** Stage 2 Part B gives
  −251,648 at m = 0.248 (p = 1e-04), and m̂'s CI is [0.212, 0.290].

**The regime rule fires instead, and must be stated carefully.** The penalty
holds at R0 = 1.5 (−503,473, p = 1e-04) and loses clustered significance at
R0 = 2.0. But the R0 = 2.0 equivalence bound is 2,296,423 against a point
estimate of 1,065,386 — **the bound exceeds the effect, so the cell cannot
resolve it either way**. Stochastic variance scales with epidemic size (94.0M
infections there against 3.5M at baseline), so the design loses power rather
than the effect provably vanishing. Relative attenuation is real
(1.13% of baseline at R0 = 2.0 against 5.58% at R0 = 1.37), so the defensible
statement is: **the penalty attenuates as the epidemic saturates and is
unresolvable at R0 = 2.0 in this design**, with the boundary above 1.5. Do not
write "the result fails at R0 = 2" and do not write "the result is general".

**Belief, oracle: significant only under the rank transform. This is the
finding that should change the paper.**

| Cell | Oracle increment | State p | Bound |
|---|---:|---:|---:|
| `base_m0` / `both_ends_m0` | +60,215 | 0.0217 | 105,827 |
| `base_m0.4314` | +139,212 | 0.0001 | 182,268 |
| `both_ends_m0.4314` | +135,943 | 0.0001 | 178,267 |
| `r0_peak_1.5_m0` | +140,583 | 0.0130 | 237,650 |
| `ascertainment_3x_m0` | +130,076 | 0.0086 | 212,645 |
| `ascertainment_5x_m0` | +166,259 | 0.0102 | 276,578 |
| `raw_fraction_m0` | **−298** | **0.9579** | **9,576** |
| `logit_m0` | **+17,658** | **0.2202** | 40,887 |
| `corner_both_ends_r0_1.5_raw_asc3_m0.4314` | +12,552 | 0.5137 | 43,580 |
| `r0_peak_2.0_m0` | +1,882,573 | 0.4729 | 6,120,790 |
| `corner_both_ends_r0_2.0_asc5_m0` | +728,824 | 0.6420 | 3,246,970 |

Every cell that keeps the **percentile-rank** surface is significant. Every
cell that replaces it with the **raw masking fraction** or its **logit** is
null — and the raw cell's bound is 9,576 infections, 0.27% of baseline, which
is not an underpowered null but a tight one. The two R0 = 2.0 nulls are
underpowered (bounds of 3.2M and 6.1M) and carry no information.

The transform is a **monotone reparameterization of the same proxy**. The
model's mechanism, `exp(-p_i * d_iw)`, gives no reason to prefer one over
another; percentile rank was chosen by default. It manufactures dispersion:
ranks are uniform on [0,1] by construction, while observed masking is
concentrated, so the rank surface hands the optimizer a spread of
responsiveness that the data do not contain. **The entire value of
responsiveness knowledge in this project is an artifact of that choice.**

This does not contradict Stage 0. Stage 0 asked whether the transform changes
the *variance decomposition* (it does not: ICC 0.5629 rank, 0.5630 raw) and
exonerated it on that question. Stage 3 asks whether it changes the *planner
value*, and it does, completely. The two questions have different answers and
the earlier exoneration must not be cited for the second.

**Belief, obtainable: null in 12 of 12 cells**, p from 0.65 to 0.98, with
bounds of 36,583–43,986 infections in the well-powered cells. No
specification anywhere in this sweep gives the ridge predictor a detectable
advantage over a 51-number state lookup table. Combined with Stage 1, the
proxy path has no surviving branch.

**Descriptive ratios** (Amendment 2: not binding). Action over oracle ranges
0.57 to 903 across cells and is 2.3–4.3 in the near-critical rank cells;
action over obtainable is 1.6 to 869 and has a null denominator throughout.
Neither is reportable as a stable quantity, which is why the criterion was
withdrawn rather than evaluated.

### Stage 4 — analytic grounding (done; eigenvector hypothesis falsified, adjoint grounding succeeds)

`outputs/stage4_analytic`

Five configurations, flat responsiveness (p = 0.5) throughout so the targeting
signal is pure hazard geometry. Note this is a different world from the Stage 3
cells: with homogeneous p the deterministic baseline is 3.68M at the production
share rather than 3.51M, because `exp(-p*d)` is convex in p and the published
dose was calibrated against the heterogeneous rank surface. Only within-config
comparisons are used, so this does not affect any result below — and it is the
point, since it keeps the masking surface's own ICC of 0.563 out of the
measured target.

| Config | peak R0 | rho(dose, adjoint marginal) | rho(dose, NGM sensitivity) | rho(dose, local hazard) | ICC of target | ICC of dose | KKT CV |
|---|---:|---:|---:|---:|---:|---:|---:|
| production, m = 0.4314 | 1.355 | **+0.795** | −0.256 | +0.192 | 0.369 [0.261, 0.484] | 0.130 | 0.171 |
| mid, m = 0.15 | 1.359 | **+0.854** | −0.173 | +0.386 | 0.430 [0.300, 0.563] | 0.399 | 0.178 |
| zero coupling, m = 0 | 1.369 | **+0.829** | n/a | +0.779 | 0.403 [0.277, 0.523] | 0.433 | 0.452 |
| hot, m = 0.4314 | 2.000 | **+0.776** | −0.082 | +0.027 | 0.106 [0.048, 0.172] | 0.062 | 0.169 |
| hot, m = 0 | 2.000 | **+0.631** | n/a | +0.463 | 0.593 [0.271, 0.798] | 0.332 | 0.368 |

**The pre-registered hypothesis is falsified.** The plan said the optimal
allocation should track the dominant eigenvector of the next-generation matrix,
since S/N = 0.981 makes the system near-linear. It does not. Rank correlation
between the optimizer's dose and the eigenvalue sensitivity
`sigma_i = u_i v_i / (u.v)` is **negative** at every coupled share (−0.256,
−0.173, −0.082), and the cost-adjusted version `sigma_i / n_i` is unstable in
sign across configs (+0.362, −0.053, +0.196). At m = 0 the NGM is diagonal and
the eigenvector degenerates to a unit basis vector, so the object does not
exist there at all. The textbook target is the wrong target for this problem.

The reason is that eigenvalue sensitivity answers "where does a marginal
reduction in R_eff come from", which is an asymptotic growth-rate question,
while the planner's objective is cumulative infections over 12 fixed weeks from
a given initial condition. Those coincide only in the long-run limit, and 12
weeks near R0 = 1.36 is not that limit. Reporting the eigenvector framing would
have been elegant and wrong.

**The adjoint marginal is the correct grounding, and it is strong.** Rank
correlation between the dose and the exact first-order per-capita marginal
`-dL/dd_iw / n_i`, evaluated on the zero-dose trajectory, is **+0.63 to +0.85
in every configuration**, with no sign instability and no dependence on
coupling. The optimizer is, to a good approximation, a greedy ranker on a
quantity computable from one forward simulation plus one adjoint pass. That is
a closed-form-adjacent explanation and it is checkable by anyone.

The KKT condition confirms it from the other direction. The budget constrains
`sum_i n_i d_iw`, so an interior optimum requires `dL/dd_iw = mu_w * n_i`, i.e.
constant per-capita marginal across counties. With 99.6-99.99% of counties
interior, the coefficient of variation of that quantity falls from 0.535 at
zero dose to 0.171 at the optimum (production), a 3.1x equalization.

**The action penalty now has a mechanical explanation.** A state-constant
per-capita allocation is exactly the best state-level approximation to the
target, so the share of target variance it can reproduce *is* the intraclass
correlation. ICC of the target is **0.369-0.430** across the near-critical
configs, so **57-63% of the targeting signal lives within states and is
unreachable at state resolution** — no matter what the planner knows. That is
the penalty, derived rather than simulated. For contrast the realized dose ICC
is lower still (0.130 at production), and responsiveness ICC is 0.563, i.e.
the one quantity that *is* mostly between-state is the one that turned out not
to matter.

**It also explains the regime dependence.** Going from R0 = 1.37 to R0 = 2.0 at
m = 0, the target's between-state share *rises* from 0.403 to 0.593: as the
epidemic saturates, hazard differences flatten within states and the remaining
variation is between them, so state allocation captures more of the signal.
Predicted penalty attenuation, observed penalty attenuation 5.58% -> 1.13% of
baseline. The two agree without being fitted to each other.

**One sharp untested prediction.** At R0 = 2.0 *with* production coupling the
target ICC collapses to 0.106, which predicts a **larger** relative action
penalty there, not a smaller one. No Stage 3 cell combined R0 = 2.0 with the
production share, so this is untested and falsifiable. If it fails, the ICC
explanation is incomplete.

**One caveat, since resolved by item 3.** The residual KKT CV at the optimum is
0.171 at the production share but 0.452 at m = 0 and 0.368 at hot/m = 0, which
I first read as a badly incomplete solve. Item 3 tested that directly: nine
times the iterations moves the CV from 0.575 to 0.522 (m = 0) and 0.400 to
0.385 (production) — it **plateaus** — so most of the residual is problem
structure, flat directions and counties at a boundary, not under-optimization.
The action penalty widens monotonically with iterations (ratios 1.031 and
1.025), so the published figures are conservative lower bounds. Note the CVs
here are not comparable to item 3's, which used state-mean rather than flat
beliefs.

### Item 1 — mobility as the proxy (done; the dead end generalizes)

`outputs/item1_mobility_proxy`

Masking's irreparable defect is that it is one self-reported cross-section from
July 2020, before the window opens, with no within-county variation over time.
The GeoDS/SafeGraph weekly flows (Kang et al. 2020) already on disk cover
exactly 2020-09-07 to 2020-11-23, county by county. Two indices, both oriented
so higher means more cautious: `stay_share` (within-county share of flows) and
`neg_travel` (negative outgoing flow per capita).

**They are genuinely different from masking.** ICC 0.235 and 0.270 against
masking's 0.563, Spearman with masking only +0.178 and +0.201, and a
within-county temporal SD of 13-17% of the cross-sectional SD. So this is not
masking in disguise, and it supplies the time variation Stage 1 named as the
missing ingredient.

**Panel falsification with county fixed effects — the strongest test in the
project, and the proxy fails it.** 34,082 county-weeks, 90.7% of the grid,
theta computed per county-week against the published weekly beta, clustered on
states.

| Index | pooled | week FE | county FE | county + week FE |
|---|---|---|---|---|
| `stay_share` | null | null | −1.3% [−5.9, +2.6] | **+3.3% [+0.5, +6.1]** |
| `neg_travel` | null | null | −2.4% [−6.7, +1.8] | +1.7% [−2.6, +5.6] |

Not one specification shows the expected negative within-county association,
and the single significant coefficient has **the wrong sign**: counties
transmit *more* in the weeks they move less. That is not a defective proxy, it
is **reverse causality** — movement falls in response to local outbreaks. Which
generalizes into a structural obstruction: any behavioral proxy measured
contemporaneously with the epidemic is confounded by the epidemic's effect on
behavior, so the sign of its association is uninterpretable without exogenous
variation in behavior. "Use a better-measured, time-varying proxy" is closed
for the whole class, not just for masking.

**Planner substitution, and the result that settles the belief channel.** Six
cells. Both rank surfaces have the same marginal distribution as the masking
rank surface by construction (mean 0.5, sd 0.2887), so only the *spatial
arrangement* differs.

| Cell | Surface ICC | Action | Belief, oracle | Belief, obtainable |
|---|---:|---:|---:|---:|
| `stay_share` rank, m = 0 | 0.190 | −260,572 (p 1e-04) | +39,847 (p 0.050) | +11,368 (p 0.351) |
| `neg_travel` rank, m = 0 | 0.252 | −261,440 (p 1e-04) | +59,782 (p 0.016) | +18,178 (p 0.182) |
| `stay_share` raw, m = 0 | 0.235 | −280,696 (p 1e-04) | +10,856 (p 0.279) | −25 (p 0.998) |
| `neg_travel` raw, m = 0 | 0.270 | −275,260 (p 1e-04) | +7,557 (p 0.422) | +696 (p 0.906) |
| `stay_share` rank, m = 0.4314 | 0.190 | −25,858 (p 0.421) | **+282,960** (p 1e-04) | **+106,606** (p 0.0002) |
| `neg_travel` rank, m = 0.4314 | 0.252 | +64,550 (p 0.135) | **+376,749** (p 1e-04) | **+149,605** (p 0.0003) |

Three findings, in order of importance.

1. **The action penalty is proxy-independent.** At m = 0 all four mobility
   cells reproduce it within a few percent of masking's −260,182, at p = 1e-04.
   Exactly what Stage 4's hazard-geometry explanation predicts: the result does
   not care what the responsiveness surface is.
2. **The raw transform kills the belief channel again**, on a completely
   different proxy (10,856 and 7,557, both null, bounded under 27,000). This
   replicates the Stage 3 rank artifact out of sample and removes any doubt
   that it was specific to masking.
3. **The obtainable predictor becomes significant for the first time anywhere
   in this project — and that is the strongest evidence yet that the metric is
   measuring geometry rather than epidemiology.** It happens only in the two
   cells combining the rank transform with the production coupling. The
   diagnostic in `surface_diagnostics.csv` explains why, and rules out the
   obvious confound:

| Surface | ICC | rho with population | rho with initial hazard | Ridge held-out r (weighted / raw) |
|---|---:|---:|---:|---:|
| masking | 0.563 | +0.443 | −0.311 | 0.683 / 0.478 |
| `stay_share` | 0.190 | +0.660 | −0.051 | 0.755 / **0.716** |
| `neg_travel` | 0.252 | +0.495 | −0.189 | 0.782 / **0.707** |

   The hypothesis that mobility smuggles in hazard information is **not
   supported** — these surfaces are *less* hazard-correlated than masking. What
   drives the belief value is two purely geometric properties: the within-state
   share (1 − ICC), which sets the oracle's headroom, and demographic
   predictability, which sets how much of that headroom a real planner can
   capture. Mobility scores better on both (ICC 0.19 vs 0.56; unweighted ridge
   r 0.72 vs 0.48) and **neither property has anything to do with whether the
   surface measures transmission behavior.**

   So the mobility surface yields a larger, newly significant, *obtainable*
   information value while being a **worse** measure of real behavior than
   masking — its own within-county association is null or wrong-signed. A
   significant "value of responsiveness information" can be manufactured from a
   surface with no validated epidemiological content. Together with Stage 3
   this brackets the artifact from both sides: fix the geometry and change the
   distribution (Stage 3) and the effect dies; fix the distribution and change
   the geometry (here) and it multiplies. **The belief metric is a function of
   the surface's spatial statistics, not of its epidemiology.** That is the
   formal statement of why this path is closed.

   Two further reasons the two significant cells cannot be cited as support:
   they rest on the production coupling, which Stage 2 showed is not
   distinguishable from zero (p = 0.297) and lies outside the joint CI
   [0.212, 0.290]; and Amendment 1 still binds, since no county received a dose.

**Why the action penalty vanishes in those two cells** (−25,858 and +64,550,
both null) is itself coherent and worth one line in the paper: with coupling,
protection spills to neighbours through the mobility matrix, so the *spatial*
precision of the dose matters less, while responsiveness heterogeneity at the
county where the dose lands still matters in full. Coupling therefore trades
allocation-resolution value for belief value — which is the same mechanism
Stage 2 found when the belief effect fell from 139,212 to 60,215 as coupling
went to zero, seen from the other side.

### Item 2 — border-pair natural experiment (done; clean negative, and a correction)

`outputs/item2_border_pairs`

Adjacent counties across a state line share geography, climate, labour market
and epidemic timing but face different state policy regimes. County adjacency
needed no new data: the flow files carry centroids, so a cross-border pair is
two counties in different states within a distance cutoff. **841 pairs at 50 km
(83 state-pair clusters), 6,456 at 100 km (110 clusters)**, three transmission
outcomes x four proxies x two cutoffs, through-the-origin paired slopes with
state-pairs resampled as clusters.

Of 24 specifications: **3 significant in the expected direction, 3 significant
in the wrong direction.** A coin flip. And the pattern is diagnostic — all six
sit in `theta_production`, the outcome Stage 1 flagged as entangled with the
unidentified coupling. Within that single outcome at 100 km, masking gives
−8.8% [−16.3, −1.5] while mobility gives **+8.9%** [+4.5, +13.7]: two proxies
that both claim to measure caution, significant in **opposite directions** on
the same counties in the same design. They are picking up the coupling
parameter's misspecification, not behavior. For the two outcomes not
contaminated by it (`theta_no_coupling`, `log_cori_r`), 15 of 16 specifications
are null.

**Correction to the Phase 3 cut.** Its first reason — "underpowered by
construction" — is **not supported** and should be withdrawn. At 100 km the
MDES is 4.1-10.6% of log transmission, so 10 of 12 specifications there could
have detected the model's 10.2% benchmark and did not. The design had the power
and found nothing, which is a stronger result than "too noisy to tell". Median
MDES across all 24 specifications is 7.74%. The second reason —
unidentifiability of a slope from a level — stands untouched and remains the
decisive one.

### Item 3 — solver convergence (done; the penalty is a conservative lower bound)

`outputs/item3_convergence`

Both arms re-solved at every iteration level, so the comparison cannot be
biased by unequal optimization effort.

| m | Iterations | County-arm KKT CV | Action penalty | State p |
|---|---:|---:|---:|---:|
| 0.0 | 60 | 0.5752 | −260,182 | 0.0001 |
| 0.0 | 180 | 0.5272 | −267,188 | 0.0001 |
| 0.0 | 540 | 0.5221 | **−268,267** | 0.0001 |
| 0.4314 | 60 | 0.4001 | −323,177 | 0.0001 |
| 0.4314 | 180 | 0.3861 | −328,471 | 0.0001 |
| 0.4314 | 540 | 0.3846 | **−331,129** | 0.0001 |

**The penalty widens monotonically at both shares** — ratios 1.031 and 1.025 —
so the published figures are conservative lower bounds, as predicted from the
county planner's 3,133 free directions per week against the state planner's 51.
Nine times the iterations moves the estimate by under 3.1%.

**This also corrects the Stage 4 caveat.** I read the residual KKT CV as
evidence of an incomplete solve. A 9x iteration increase moves it from 0.575 to
0.522 and from 0.400 to 0.385, i.e. it **plateaus**, so most of the residual is
problem structure — flat directions and counties at a boundary — not
under-optimization. The correct statement is that the solve is at its own
plateau and the remaining optimality gap does not threaten any reported
contrast. Two notes: the state arm's CV (0.96 and 0.63) is **not** a
convergence diagnostic, because a state-constant per-capita allocation cannot
equalize per-county marginals by construction; and these CVs are not comparable
to Stage 4's, which used flat beliefs rather than state-mean beliefs.

## Remaining plan, revised

### Phase 3 — demographic matching: CUT, and why

The original Phase 3 (cross-county pairs matched on demographics, two-way
clustering) should be cut to a power calculation, for two reasons:

1. ~~It is **underpowered by construction**.~~ **WITHDRAWN 2026-12-07 — this
   was wrong.** Item 2 ran the design: 6,456 cross-border pairs at 100 km give
   110 state-pair clusters and an MDES of 4.1-10.6% of log transmission, so 10
   of 12 specifications at that cutoff could have detected the model's 10.2%
   benchmark. The matched design is adequately powered and returns a null; that
   is a stronger result than the one this reason assumed. Reason 2 below is the
   decisive one and is unaffected.
2. The border-pair design is **unidentifiable, not merely underpowered**. It
   would have to recover a responsiveness *slope* from a masking *level*, and no
   county in the historical record received a dose, so there is no variation in
   the treatment whose heterogeneous effect is the estimand. This is the cleaner
   kill and it should be stated as such.

**Run instead** — done, see Phase 3 below.

### Phase 3 — dose variance decomposition (done)

`outputs/phase3_dose_variance`

Population-weighted between/within-state decomposition of the stored plans.

| Quantity | SD | Between SD | Within SD | ICC |
|---|---:|---:|---:|---:|
| Responsiveness (truth) | 0.2329 | 0.1747 | 0.1540 | **0.563** |
| Responsiveness (predicted) | 0.1898 | 0.1271 | 0.1409 | 0.449 |
| Oracle dose | 0.1216 | 0.0430 | 0.1137 | **0.125** |
| Epidemic-only dose | 0.1443 | 0.0520 | 0.1346 | 0.130 |
| State-action dose | 0.0504 | 0.0504 | 0.0000 | 1.000 |
| Hazard driver | 0.0009 | 0.0004 | 0.0005 | 0.355 |

**87.5% of the optimal allocation's variation is within states** (ICC 0.125,
range 0.069–0.222 across weeks) while **56.3% of responsiveness variation is
between them.** A state-constant action has zero within-state variation and
58% less total spread than the optimum requires, which is the −456,511 action
penalty explained geometrically.

| Pair (population-weighted) | Overall r | Within-state r | Retained |
|---|---:|---:|---:|
| Predicted vs true responsiveness | 0.683 | 0.579 | 84.8% |
| Oracle dose vs responsiveness | −0.032 | 0.134 | — |
| Oracle dose vs hazard driver | 0.404 | 0.298 | 73.7% |
| Oracle dose vs epidemic-only dose | 0.797 | 0.776 | 97.4% |

**A hypothesis this refutes.** The predictor is *not* a state-mean detector: it
retains 84.8% of its correlation with the truth after state means are removed
(within-state r = 0.579). Any claim that it merely recovers state averages is
unsupported and should not appear in the paper. (Note r = 0.683 weighted versus
0.478 unweighted; the weighted figure is the relevant one because the budget is
population-weighted, and the predictor is more accurate in large counties.)

**The actual mechanism** is that the optimum barely keys on responsiveness.
The oracle's dose correlates −0.032 with responsiveness and +0.404 with the
hazard driver, and within states its allocation is 97.4% identical to the
uninformed planner's. The optimizer allocates by the product `p x hazard` and
the hazard term dominates. This is why the whole responsiveness channel is
worth 5.6% while action freedom is worth 13%, and why real within-state
predictive signal converts into almost no allocation gain.

**Still open:** the 3.9% recovery (5,489 of 139,736) needs an explanation other
than resolution. The likely candidate is tail shrinkage — the predictor's SD is
0.190 against the truth's 0.233, compressing the extremes the optimizer
concentrates dose on. Testable via top-decile rank correlation, or by feeding
the optimizer a rank-preserving variance-matched predictor. Not established;
do not assert it.

### Phase 3b — equivalence bounds and mechanism intervals (done)

`outputs/phase3_closed_inference`

Two gaps closed: the null results had no equivalence test, and the mechanism
had no uncertainty. Bounds are the smallest margin at which TOST rejects, so no
margin is chosen after seeing the data; a reader compares the bound to whatever
threshold they consider decision-relevant.

| Contrast | Difference | Draw bound | Clustered bound |
|---|---:|---:|---:|
| Predictor vs state mean | 5,489 | 6,615 | **42,656** |
| County belief @ state actions | 5,988 | 7,149 | **36,841** |
| Model coarsening (flat belief) | −6,350 | 7,729 | **61,624** |
| Model coarsening (state belief) | −6,389 | 7,521 | **50,377** |
| State mean vs epidemic-only | 57,883 | 59,569 | 129,161 |
| Oracle vs state mean | 139,736 | 141,577 | 182,742 |
| Action coarsening (state belief) | −322,762 | 324,981 | 399,988 |
| Action coarsening (county belief) | −456,511 | 459,281 | 552,770 |

**The small effects are bounded loosely, not shown to be zero.** Clustered
bounds run 6–10x the draw-level bounds. The county-resolution increment must be
reported as "ruled out above 42,656 infections — 21.6% of the oracle gap", not
as "zero". The two action contrasts and the oracle advantage cannot be bounded
below even the full oracle gap, so those effects are solid.

**The ceiling is structural and no simulation budget can lower it.** The
clustered bound is driven by between-state heterogeneity across the 51 units,
not by draw noise, which is why it sits ~7x above the draw bound. More draws
shrink the draw bound and leave the clustered one essentially unchanged. **This
design cannot resolve effects below roughly 40,000 infections (1.2% of
baseline) at any simulation budget, because there are only 51 states.** That
sentence replaces the earlier hand-waved "structural power ceiling".

Mechanism, with states resampled as clusters (2,000 replicates, 95% percentile):

| Quantity | Estimate | 95% CI |
|---|---:|---|
| ICC responsiveness | 0.563 | [0.473, 0.647] |
| ICC predicted responsiveness | 0.449 | [0.265, 0.575] |
| ICC oracle dose | 0.125 | [0.079, 0.181] |
| **ICC gap (truth − dose)** | **0.438** | **[0.346, 0.527]** |
| Predictor vs truth, within-state r | 0.579 | [0.513, 0.632] |
| Oracle dose vs responsiveness r | −0.032 | [−0.106, +0.039] |
| Oracle dose vs hazard r | 0.404 | [0.333, 0.475] |

All four Phase 3 claims survive. The ICC gap excludes zero by a wide margin;
the within-state correlation excludes zero decisively, so the predictor is
definitively not a state detector; the dose-responsiveness correlation straddles
zero, so the optimum keys on the hazard rather than on responsiveness. Phase 3's
explanatory story is on firmer ground than Phase 2's small nulls.

### Phase 4 — budget and transmission sweeps, re-aimed

Keep, but change the target. Originally: show the result is state-dependent.
Now: test whether **action-resolution dominance** holds across regimes. Sweep
mobility share and β; the archive's `population_control_grid.csv` shows the
planner ordering inverting at β = 0.36 under the superseded framework, so this
is a real risk to the headline. If county-action freedom beats responsiveness
information at every budget and every β, that is the paper's robust claim; if it
inverts, the inversion point is the finding.

### Stage 5 — DELETED

Conditional on Stage 1 surviving; it did not. Amendment 1 also establishes that
a Stage 1 positive would not have licensed it, since Stage 5 would have been
measuring the value of information about a transmission *level* rather than
about the response *slope* the optimizer consumes.

### Loose ends worth closing

- **(closed 2026-12-07)** The test formerly called `wild_cluster_bootstrap` is
  a cluster-level Rademacher sign-flip randomization test, **not** the
  Cameron–Gelbach–Miller wild bootstrap-t (no studentization, no null-imposed
  restricted estimator). Function, `test` field and docstring are now
  `state_sign_flip_randomization`, and the null quantiles are keyed
  `null_low`/`null_high` instead of `ci_low`/`ci_high` — they are quantiles of
  the null distribution, **not** a confidence interval, and must never appear
  under a "95% CI" heading. Cluster-robust intervals come from
  `clustered_equivalence`.
- Randomization p-values sit at the 1/21 floor with 20 permutations. The
  observed gain is ~15 null SDs above the null mean, so the permutation count is
  the binding constraint, not the evidence. 199 seeds gives a 0.005 floor
  (~1 hour on 8 cores).
- The scrambled control ran only at alignment 0. The alignment grid
  (0.25/0.5/0.75) would locate the crossover the archive put near 0.6.

## Paper changes required

The framing must shift from "county-level behavioral information improves
allocation" to **"allocation resolution dominates behavioral information"**.
This is a stronger result than the one originally sought, and it is the only
one that survives state-level clustering.

In `milestone.tex`:

- Rewrite "Planned Control Experiments" from future to past tense with the
  measured numbers; both controls are now run.
- Replace the 1.27% headline with the cold-start 1.81%, or better, the
  1.2–1.8% range plus the statement that no value in that range is
  distinguishable from the state-mean planner.
- Add the resolution decomposition table as the main result.
- Fill the ridge held-out accuracy placeholder with r = 0.683 population-weighted
  (0.478 unweighted), and state which weighting is used.
- Do **not** describe the predictor as recovering only state averages; Phase 3
  refutes that (within-state r = 0.579, 84.8% retained).
- Add the dose-variance decomposition as the mechanism section: the optimum
  varies within states (ICC 0.125) and keys on the hazard, not responsiveness
  (r = −0.032).
- Reconcile the hazard notation: the text at line ~380 writes
  `f_i = 1 - exp(-a_i p_i / N_i)` while the code implements `exp(-p_i d_iw)`.
- Mechanical fixes still outstanding: `\bibliography{sample-base}` points at a
  nonexistent file (it is `refs.bib`), `\bibliographystyle{plain}` should be
  `ACM-Reference-Format`, `\label{tab:placeholder}` is unrenamed, and
  `\renewcommand{\shortauthors}` is absent.
- **Declare the responsiveness transform and report that it drives the belief
  result.** The paper currently maps masking to responsiveness by percentile
  rank without saying so or justifying it. Stage 3 shows the oracle belief
  effect is significant under rank and null under the raw fraction and the
  logit. This must appear as a limitation in its own right, not a footnote: the
  value attributed to responsiveness knowledge is an artifact of a
  reparameterization the model gives no basis for choosing.
- **Describe the action result as within-unit targeting, not a metapopulation
  effect.** It survives at m = 0 (-260,182, p = 1e-04), so any text implying
  the mobility network produces it is wrong. Report the m = 0 figure alongside
  the production one.
- **State the mobility share honestly.** The held-out data cannot distinguish
  the production 0.4314 from 0 (p = 0.297), and 0.4314 lies outside the joint
  CI [0.212, 0.290]. Report spatial claims across the interval and say the
  production value came from the worse-fitting calibration family.
- **Add the regime qualification.** The action penalty is 5.58% of baseline at
  R0 = 1.37 and 1.13% at R0 = 2.0, where it is unresolvable (equivalence bound
  2.3M against a 1.07M estimate). Write "attenuates as the epidemic saturates,
  unresolvable at R0 = 2.0 in this design", not "fails at R0 = 2".
- **Correct the weekly beta claim.** The weekly fit is an identity (fitted is
  observed to 7 significant figures, zero degrees of freedom) and has no
  spatial validation, so it cannot be cited as model validation.
- **Name the inference test correctly.** It is a cluster-level sign-flip
  randomization test over 51 states, not a wild cluster bootstrap-t, and its
  null quantiles are not a confidence interval.
- **Add the analytic grounding, and report the hypothesis that failed.** The
  optimizer tracks the adjoint per-capita marginal (Spearman +0.63 to +0.85
  across five configurations), not the NGM dominant eigenvector, whose rank
  correlation with the dose is negative at every coupled share. Publishing the
  eigenvector framing would have been elegant and wrong; the negative is worth
  a paragraph because it is the natural thing a reader would assume.
- **Derive the action penalty instead of only measuring it.** ICC of the
  analytic target is 0.369-0.430, so 57-63% of the targeting signal is
  within-state and unreachable at state resolution. Pair this with the
  regime result: at R0 = 2.0 and m = 0 the target ICC rises to 0.593 and the
  penalty attenuates to 1.13%, as predicted.
- **Report the optimizer's residual optimality gap.** KKT coefficient of
  variation at the optimum is 0.171 at the production share and 0.452 at m = 0,
  with 99.6%+ of counties interior. The solve is incomplete, which makes the
  m = 0 action penalty a conservative lower bound rather than a point estimate.
- Future Work and Team Contributions do not mention the controls.

## Why this is a dead end, with the evidence attached

Seven obstructions, each now measured rather than asserted:

1. **Estimation, not relevance.** Of the oracle's 197,619 infections, 29.3% is a
   state constant and 70.7% (139,736) is genuine county-level signal that *is*
   significant at p < 1e-04. The obtainable predictor recovers 3.9% of that
   county-level component — 5,489 infections at p = 0.81, and that null repeats
   in 12 of 12 Stage 3 specification cells (p 0.65 to 0.98). The estimator
   cannot reach the channel despite carrying genuine within-state signal
   (within-state r = 0.579). This is an estimation failure rather than
   irrelevance, which is worse news for the method, because it cannot be fixed
   by arguing the mechanism matters. **Superseded in part by obstruction 5:**
   the channel's apparent value is itself specification-dependent, so "the
   channel is valuable and unreachable" overstates what survives.
2. **Inference.** With states as the unit, G = 51 and no obtainable effect
   survives. Structural, not a sample-size problem: masking varies mostly
   between states (ICC 0.563, CI [0.473, 0.647]), so county-level data adds no
   independent units. Quantified: the clustered equivalence bound floor is
   ~40,000 infections (1.2% of baseline), it sits ~7x above the draw-level
   bound, and no simulation budget lowers it because it is driven by
   between-state heterogeneity rather than draw noise. Any future study using
   county masking as the proxy inherits this ceiling. **Caveat for honesty:**
   this cuts both ways — the obtainable effects are bounded, not disproved, and
   a true increment anywhere below ~43,000 infections is consistent with our
   data. The claim is that the design cannot establish such an effect, not that
   it is absent.
3. **Direction.** A misaligned proxy costs 228,187 infections across all 20
   seeds. The design is not insensitive to the proxy — it is highly sensitive,
   which makes a wrong proxy dangerous rather than merely useless.
4. **Channel.** Allocation resolution dominates behavioral information. A
   perfect county responsiveness oracle is worth 2.3x to 4.3x less than simply
   being allowed to allocate per-county, in the near-critical rank cells. The
   ratio itself is not reportable as a stable quantity — across Stage 3 cells
   it ranges 0.57 to 903 — which is why Amendment 2 withdrew the pre-registered
   ratio criterion. The defensible version is the pattern, not a number: the
   action penalty survives 10 of 12 specification cells at clustered
   p = 1e-04, while the obtainable belief increment is null in all 12.
5. **Specification.** The oracle belief effect exists only under the
   percentile-rank responsiveness surface. Replacing it with the raw masking
   fraction gives −298 infections (p = 0.96, bounded under 9,576, a tight null,
   not an underpowered one); the logit gives +17,658 (p = 0.22). These are
   monotone reparameterizations of the same proxy and the model's mechanism
   provides no basis for choosing among them. Percentile rank manufactures
   uniform dispersion that the observed masking distribution does not have, and
   hands it to the optimizer. So the quantity the project was built to
   estimate has no specification-independent value in this model — an
   obstruction that no amount of better estimation or better data addresses.

6. **Reverse causality in any contemporaneous proxy.** Mobility supplies the
   within-county time variation masking structurally lacks, and its
   within-county association with transmission is null in three of four
   specifications and **significantly the wrong way** in the fourth: counties
   transmit more in the weeks they move less, because movement falls in
   response to local outbreaks. Behavior is an outcome of the epidemic as well
   as an input to it, so the sign of a contemporaneous behavioral proxy's
   association is uninterpretable without exogenous variation in the behavior.
   This closes the entire class, not one survey.
7. **The belief metric measures geometry, not epidemiology.** The value the
   model assigns to county responsiveness knowledge is fixed by two properties
   of the surface that have nothing to do with transmission: its within-state
   share, which sets the oracle's headroom, and its demographic predictability,
   which sets how much a real planner can capture. Holding geometry fixed and
   changing the distribution kills the effect (Stage 3: raw fraction, −298,
   bounded under 9,576); holding the distribution fixed and changing the
   geometry multiplies it (Item 1: mobility rank surfaces, oracle +282,960 and
   +376,749, obtainable +106,606 and +149,605, both significant for the first
   time in the project) — using a surface whose own within-county association
   with transmission is null or wrong-signed. A significant, obtainable "value
   of responsiveness information" can therefore be manufactured from a surface
   with no validated epidemiological content, which disqualifies the metric
   rather than the particular proxy.

Together: the obtainable approximation is statistically indistinguishable from
a state lookup table in every well-identified specification tested, the
oracle version's value is a function of the surface's spatial statistics rather
than its epidemiological content, both candidate proxies fail their own
necessary condition — masking within states (Stage 1), mobility within counties
and in a powered border-pair design (Items 1 and 2) — and the quantity the
optimizer actually consumes is a response slope that no observational record
without intervention dose variation can identify (Amendment 1). Meanwhile the one robust effect in the model — allocation
resolution — is not about behavior at all, does not need the proxy, and now has
an analytic basis: 57-63% of the targeting signal lives within states
(Stage 4), so state-resolution allocation cannot reach it regardless of what
the planner knows. That is a dead end with a reason, and the robust finding
that remains is worth reporting on its own terms.
