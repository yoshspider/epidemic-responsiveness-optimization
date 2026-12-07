# Pre-registration: decision rules fixed before the analyses are run

Written 2026-12-07, before Stages 1–4 below are executed. The point of writing
this first is that a null result is only credible if the rule for declaring it
was fixed in advance. Everything already run (Phases 0–3b) is exploratory and
is labelled as such; everything below is confirmatory against these rules.

Do not edit a decision rule after seeing the result it governs. If a rule turns
out to be badly specified, add a dated amendment saying so and why, and keep
the original text.

## The power envelope (established, constrains everything below)

The clustered equivalence bound floor for this design is **~40,000 infections,
1.2% of the epidemic-only baseline.** It is driven by between-state
heterogeneity across 51 units, not by simulation noise, so it does not fall
with more draws (`outputs/phase3_closed_inference`).

**Consequence, binding on all stages:** any effect whose plausible magnitude is
below ~40,000 infections cannot be established by this design at any compute
budget. For such effects the only honest output is an upper bound. No stage
below may claim a positive finding smaller than this floor.

## Terminal-negative standard

A negative result is reported as *closing* the line of inquiry only if it
carries all three of:

1. **A bound**, not merely a failed rejection — the smallest effect the data
   rule out, by the clustered equivalence procedure.
2. **A reason the bound cannot be improved within this design** — which
   quantity is binding (clusters, identification, confounding), and why more
   data or compute of the same kind does not move it.
3. **A statement of what would be required instead** — the different data or
   design that could answer it, with its cost, so a reader can judge whether
   the question is worth reopening.

A negative missing any of the three is reported as "not established", not as
a dead end.

## Stage 0 — transform check (minutes)

Percentile-rank responsiveness forces a uniform marginal and may be creating
the between-state structure the mechanism argument rests on.

**Run:** population-weighted ICC of raw July masking fraction, its logit, and
the percentile rank, with state-clustered bootstrap intervals.

**Decision rule.** If the raw-fraction ICC falls outside the rank ICC's 95% CI,
the rank transform is materially altering the spatial structure. Every
subsequent stage then reports results under raw fractions as primary and ranks
as a sensitivity, and the Phase 3 mechanism claim is restated in terms of the
raw variable.

## Stage 1 — does the proxy predict realized transmission? (the falsification test)

The project assumes county masking indexes county responsiveness. That
assumption has never been confronted with data. Note this stage tests the
*premise*, and its outcome does not bear on Stage 3.

**Run:**
1. Estimate a county-level transmission deviation `theta_i` by fitting
   `beta_iw = beta_w * exp(theta_i)` to county-week incidence within the
   existing forward model, penalized toward zero, using only the eight
   calibration weeks.
2. Independently, estimate county weekly R_t by the Cori et al. method as a
   model-free check. Both are reported; they must agree in sign and rank
   ordering or neither is used.
3. Regress `theta_i` on July masking: (a) raw, (b) with state fixed effects.
   Inference by state-clustered wild bootstrap and the clustered equivalence
   procedure already implemented.

**Decision rules.**

- **Falsified.** If the within-state (state-fixed-effects) coefficient is not
  distinguishable from zero *and* its clustered bound excludes an association
  large enough to generate a 40,000-infection allocation effect, the premise is
  falsified at its source: masking does not measure what the model assumes.
  This is a terminal negative under the standard above. Record the bound, name
  confounding and the 0.563 ICC as the binding constraints, and state the
  required alternative (panel behavioral measurement with within-state
  variation, e.g. CTIS from 2020-09-08 onward, which post-dates the July
  cross-section and so cannot serve the current design).
- **Survives.** If masking predicts within-state realized transmission, the
  project is re-founded rather than rescued: `theta_i` replaces the assumed
  `p_i` as an *estimated* responsiveness surface, and Stage 5 becomes
  available. Report the estimated surface's ICC and its correlation with
  masking.
- **Between-state only.** If the raw association is present but the
  within-state one is not, report it as confounded and not usable, and treat it
  as the falsified branch. Do not report the raw association as support.

### Amendment 1 (2026-12-07, before Stage 1 results were seen)

The original Stage 1 rule says a within-state null means "masking does not
measure what the model assumes". Writing the estimator exposed that this is
imprecise in a way that matters, so the rule is narrowed. The original text
above stands unedited.

The model's `p_i` is a **response slope**: how much county `i`'s transmission
falls per unit of intervention dose. It enters only through `exp(-p_i * d_iw)`,
so when `d = 0` it has no effect on transmission at all. The historical record
contains no county that received a dose. **The slope is therefore unidentified
from these data no matter what this stage returns**, and no analysis of the
2020 case series can identify it.

What Stage 1 actually tests is the **necessary condition**: that masking indexes
a transmission *level*, since a county whose residents mask more should transmit
less whether or not a budget is allocated. So:

- A **null** remains decisive. If masking does not predict realized
  transmission, it is not measuring transmission-relevant behavior, and it
  cannot be measuring a transmission-response slope either.
- A **positive** is necessary but **not sufficient**, and must not be reported
  as validating the proxy. It would establish that masking indexes behavior
  that affects transmission, leaving the slope unidentified. The honest
  statement in that branch is: "the proxy passes a necessary condition; the
  quantity the model needs remains unidentifiable without intervention
  variation."

This makes the level/slope gap a structural obstruction in its own right,
independent of statistical power, and it belongs in the dead-end argument
whichever way Stage 1 comes out. It also means the Stage 1 positive branch does
**not** license Stage 5 on its own: Stage 5 would be measuring the value of
information about a level, not about the slope the optimizer uses.

**Benchmark for the bound.** The model attributes to responsiveness a hazard
reduction of `1 - exp(-1 * 0.10712) = 10.2%` across the full percentile range
at the production dose. Stage 1 reports the implied log-transmission difference
across the observed masking range, with its clustered interval, against that
10.2% figure.

## Stage 2 — is the metapopulation coupling identified?

Holdout county-day RMSE moves 0.95% between mobility share 0.248 and 0.0
(`outputs/weekly_case_calibration/summary.csv`), while the experiments run at
0.4314, taken from a model family with worse holdout RMSE (3.567 vs 2.418).

**Run:** profile holdout RMSE over a grid of mobility share from 0 to 0.6,
with block-bootstrap intervals resampling counties within states, to obtain an
identified interval. Then re-solve the headline arms — epidemic-only, state
mean, oracle, and the two state-action arms — at mobility share 0.0, 0.15,
0.248, and 0.4314.

**Decision rules.**

- If the identified interval for mobility share **includes 0**, the
  metapopulation structure is not supported by these data. Every spatial claim
  must then be reported across the whole interval, and the paper must say the
  coupling is unidentified.
- If the **action-resolution result holds in sign and clustered significance at
  every mobility share including 0**, that is a *strengthening*: the result does
  not depend on the weakest-identified part of the model, and should be
  reframed as a within-unit targeting result rather than a metapopulation one.
- If the action-resolution result **changes sign or loses clustered
  significance anywhere in the identified interval**, the spatial claim is
  unsupported — terminal negative, reporting the mobility share at which it
  fails.

## Stage 3 — specification robustness of the one positive result

Action resolution (322,762–456,511 infections, clustered p < 1e-04) is the only
finding large enough to clear the power envelope. It must survive the
specification choices that were made by default rather than by argument.

**Run**, one factor at a time from the base case, plus the two extreme corners:

| Factor | Base | Alternatives |
|---|---|---|
| Mechanism | `recipient` | `both_ends` (correct for masks; quadratic in local dose) |
| Regime | R0 ~0.96–1.36 | beta rescaled to peak R0 1.5 and 2.0 |
| Responsiveness transform | percentile rank | raw fraction, logit |
| Ascertainment | 1x | 3x, 5x multiplier on initial infectious |
| Mobility share | 0.4314 | 0.0, 0.248 (shared with Stage 2) |

**Decision rules.**

- **Robust positive** if the action-resolution contrast keeps its sign and
  clustered significance in every cell, and the ratio of action to belief
  resolution stays above 10:1. Report the range across cells, not the base-case
  point estimate.
- **Regime-dependent** if it holds near R0 = 1 but fails at 1.5 or 2.0. Then the
  finding is a near-critical phenomenon and must be reported as such — a real
  but narrow result, not a general one.
- **Terminal negative** if it fails under `both_ends` or at a mobility share
  inside the Stage 2 identified interval. Those are not robustness checks;
  `both_ends` is the more defensible specification for masking, and an
  unidentified parameter cannot be fixed at a convenient value.

### Amendment 2 (2026-12-07, written after the first three Stage 3 cells, before the remaining nine)

The Stage 3 rule above requires "the ratio of action to belief resolution stays
above 10:1". That criterion is withdrawn as unusable. The original text stands
unedited.

It is ambiguous and, on the only two readings available, wrong:

- Against the **obtainable** belief increment (`county_predictor` minus
  `state_mean`, the quantity a real planner could buy), the ratio is
  unbounded, because the denominator is statistically indistinguishable from
  zero. A ratio with a null denominator is not a decision rule.
- Against the **oracle** belief increment (`exact_county_scores` minus
  `state_mean`), the ratio is 2.3 at the production mobility share and 4.3 at
  m = 0 — nowhere near 10. The rule as written would declare the Phase 2
  result non-robust on data that were already in hand when it was drafted.

The error was conflating those two increments, which differ by a factor of
roughly 25 and answer different questions.

**Replacement (binding).** The action-resolution contrast is a robust positive
if it keeps its **sign** and its **state-clustered significance** (p < 0.05 on
the 51-cluster sign-flip randomization) in every cell. Nothing else is
binding. Both ratios are reported descriptively, per cell, with the obtainable
one flagged as a ratio to a null. The regime-dependent and terminal-negative
rules are unchanged.

This loosens the bar, so it is recorded here with its reason rather than
applied silently. It does not loosen the terminal conditions, which are the
rules that can still kill the result.

### Amendment 3 (2026-12-07, same point in the run)

The Stage 3 terminal condition "fails under `both_ends`" needs a scope note.
At **m = 0 the two mechanisms are the same function**: `recipient` applies
`exp(-p*d)` to the susceptible side, `both_ends` applies `exp(-p*d/2)` to both
sides, and with no mobility both factors are local, so the hazard is
`beta * exp(-p*d) * i/n` either way. Verified numerically: max absolute hazard
difference 3.5e-18 at m = 0 against 3.3e-04 at m = 0.4314.

So the `both_ends` cell has content only at m > 0, where the infectious
county's own protection multiplies *before* mobility mixing. The m = 0 cell is
retained as an identity check on the implementation, not as a robustness cell,
and the terminal condition is read against the m > 0 `both_ends` cells.

## Stage 4 — analytic grounding (only if Stage 3 returns a positive)

With S/N = 0.981 the system is near-linear, so the optimal allocation should
track the dominant eigenvector of the next-generation matrix.

**Run:** construct the weekly NGM, compute its dominant eigenvector, and
measure (a) the correlation between the optimized dose and
eigenvector-weighted reproduction contribution, and (b) the fraction of that
eigenvector representable by a piecewise-constant function on each spatial
partition.

**Decision rule.** If the representable fraction predicts each partition's
realized performance loss, the resolution result is explained analytically and
is reported as a modifiable-areal-unit result with a theoretical basis. If it
does not, report the simulation result alone and state that the mechanism is
not established.

## Stage 5 — information-quality curve (only if Stage 1 survives)

Conditional on an estimated responsiveness surface existing. Synthetic proxies
at controlled correlation with the estimated surface, variance-matched so
accuracy is separated from shrinkage.

**Decision rule.** Report the break-even correlation below which a proxy is
harmful and the correlation required to exceed the 40,000-infection floor. If
the required correlation exceeds what any plausible proxy achieves — masking
reaches 0.683 population-weighted against the *assumed* surface — the
specification is the deliverable and the line is closed by cost rather than by
a null.

## Expected end state

The most likely outcome, stated in advance so it cannot be presented as a
surprise: **a terminal negative on the behavioral premise at Stage 1, with a
robust positive on allocation resolution from Stages 2–4.** Those are logically
independent — Stage 1 tests whether masking measures responsiveness, Stage 3
tests whether allocation granularity matters, and the latter needs no
behavioral data at all.

That combination is a complete contribution: a quantified, bounded, reasoned
closure of the proxy approach, plus a positive result on allocation resolution
connected to the modifiable-areal-unit problem and to the vaccine-allocation
literature, where targeting by contact structure is already known to dominate
targeting by demographic attributes.
