"""Inference for paired planner comparisons, with the assumption each test buys.

Every arm is evaluated on the same ``DRAWS`` common-random-number realizations,
so the unit of analysis is the per-draw difference in modeled infections. The
draw-level variance, which dominates the raw totals, cancels; what remains is
the variance of the difference, which is one to two orders of magnitude smaller.

Four tests are reported for every contrast, in order of weakening assumptions.
They are not alternatives to choose between after seeing the answer: all four
are pre-specified and all four are reported, so that a reader can see the claim
does not rest on a distributional assumption.

``paired_t``        Normality of the mean difference. Most powerful if it holds.
``wilcoxon``        Symmetry of the difference distribution. No normality.
``sign_test``       Only that positive and negative draws are equally likely
                    under the null. Immune to a single outlier draw.
``sign_flip``       Exact. Enumerates all 2**k sign assignments under the sharp
                    null that the allocation changed no draw's outcome. This is
                    the design-based test: its validity comes from the common
                    random numbers, not from any model of the outcome.

Two further functions serve the dead-end argument rather than the positive one.
``equivalence`` (TOST) converts "we failed to reject" into "we can reject any
effect larger than the margin", which is the only form in which a null result
is evidence. ``mdes`` reports the smallest true effect the design could have
detected, which bounds what a larger run of the same design could ever find.

``randomization`` tests against a different and more demanding null: not "this
planner does nothing" but "this planner does no better than a planner handed a
signal with the same distribution and no county-level content".
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import binom

from .responsiveness_mechanisms import RECOVERY_PROBABILITY, force
from .replay_inputs import (
    DRAWS,
    ITERATIONS,
    TRIAL_SEED,
    budget_for_target,
    load_replay,
    masking_truth,
    planner,
    predict,
    scramble,
    state_mean_response,
    svi_features,
    uniform_draws,
)

ALPHA = 0.05
POWER = 0.8
MAX_EXACT = 22


def _differences(treatment, control):
    """Per-draw reduction in infections achieved by ``treatment`` over ``control``."""
    treatment = np.asarray(treatment, dtype=float)
    control = np.asarray(control, dtype=float)
    if treatment.shape != control.shape or treatment.ndim != 1:
        raise ValueError("treatment and control must be paired one-dimensional arrays")
    if len(treatment) < 3:
        raise ValueError("at least three paired draws are required")
    return control - treatment


def paired_t(treatment, control):
    """Paired t-test on the per-draw difference.

    Assumption: the mean difference is approximately normal. Each draw's total
    is a sum over 3,133 counties and 84 days, so the central limit theorem is a
    reasonable approximation for the total; with k draws the test statistic is
    referred to t with k - 1 degrees of freedom. This is the most powerful of
    the four tests when the assumption holds, and it is the test whose failure
    to reject is reported in the paper.
    """
    diff = _differences(treatment, control)
    k = len(diff)
    statistic, p = stats.ttest_rel(control, treatment)
    sd = diff.std(ddof=1)
    half = stats.t.ppf(1 - ALPHA / 2, k - 1) * sd / np.sqrt(k)
    return dict(
        test="paired_t",
        statistic=float(statistic),
        p_value=float(p),
        mean_difference=float(diff.mean()),
        sd_difference=float(sd),
        draws=k,
        degrees_of_freedom=k - 1,
        ci_low=float(diff.mean() - half),
        ci_high=float(diff.mean() + half),
        assumption="mean of the paired difference is approximately normal",
    )


def wilcoxon(treatment, control):
    """Wilcoxon signed-rank test on the per-draw difference.

    Assumption: the difference distribution is symmetric about its center. Drops
    normality while keeping most of the t-test's power. With k = 16 the smallest
    attainable two-sided p-value is 2 / 2**16, so the test is not power-limited
    by its own discreteness at conventional levels.
    """
    diff = _differences(treatment, control)
    if np.allclose(diff, 0):
        return dict(
            test="wilcoxon",
            statistic=0.0,
            p_value=1.0,
            draws=len(diff),
            assumption="difference distribution is symmetric about its center",
            note="all paired differences are zero",
        )
    statistic, p = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return dict(
        test="wilcoxon",
        statistic=float(statistic),
        p_value=float(p),
        draws=len(diff),
        assumption="difference distribution is symmetric about its center",
    )


def sign_test(treatment, control):
    """Exact binomial test on the number of draws the treatment improves.

    Assumption: under the null a draw is equally likely to favor either arm.
    This discards effect magnitudes entirely, which is the point: it cannot be
    driven by one extreme realization. It is the weakest test and the one worth
    quoting when the t-test is significant but the differences are skewed.
    """
    diff = _differences(treatment, control)
    nonzero = diff[diff != 0]
    if len(nonzero) == 0:
        return dict(
            test="sign",
            statistic=0,
            p_value=1.0,
            draws=len(diff),
            ties=len(diff),
            assumption="each draw equally likely to favor either arm",
        )
    wins = int((nonzero > 0).sum())
    result = stats.binomtest(wins, len(nonzero), 0.5, alternative="two-sided")
    return dict(
        test="sign",
        statistic=wins,
        trials=len(nonzero),
        p_value=float(result.pvalue),
        draws=len(diff),
        ties=int(len(diff) - len(nonzero)),
        assumption="each draw equally likely to favor either arm",
    )


def sign_flip(treatment, control, seed=20201207, samples=200000):
    """Exact design-based test by enumerating sign assignments.

    Assumption: the sharp null that the allocation changed no realization's
    outcome. Under it, each draw's observed difference could equally have come
    out with the opposite sign, because the two arms saw identical random
    numbers. Enumerating all 2**k sign vectors gives an exact p-value with no
    distributional assumption whatsoever. Above ``MAX_EXACT`` draws the
    enumeration is replaced by a Monte Carlo sample and reported as such.

    This is the test to lead with. Its validity rests on the common-random-number
    construction in ``replay_inputs.uniform_draws``, which is a fact about the
    experiment rather than an assumption about the data.
    """
    diff = _differences(treatment, control)
    k = len(diff)
    observed = abs(diff.mean())
    if k <= MAX_EXACT:
        bits = (np.arange(1 << k, dtype=np.int64)[:, None] >> np.arange(k)) & 1
        means = ((1 - 2 * bits) @ diff) / k
        exact = True
        draws_used = 1 << k
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice([-1.0, 1.0], size=(samples, k))
        means = (signs @ diff) / k
        exact = False
        draws_used = samples
    extreme = int((np.abs(means) >= observed - 1e-12).sum())
    p = extreme / draws_used if exact else (1 + extreme) / (1 + draws_used)
    return dict(
        test="sign_flip",
        p_value=float(p),
        mean_difference=float(diff.mean()),
        draws=k,
        enumerations=int(draws_used),
        exact=bool(exact),
        assumption="sharp null of no effect on any realization (design-based)",
    )


def equivalence(treatment, control, margin):
    """Two one-sided tests: can we reject an effect as large as ``margin``?

    A non-significant difference is not evidence of no difference. TOST supplies
    that evidence: it rejects the composite null that the true mean difference
    lies outside (-margin, +margin). A significant TOST licenses the sentence
    "any effect larger than ``margin`` infections is ruled out at the 5% level",
    which is the claim a dead-end argument actually needs.

    ``margin`` must be chosen before the data are seen and justified on
    substantive grounds. The natural choice here is the smallest reduction that
    would change a planning decision; the published oracle gap is the natural
    upper reference point for the scale.
    """
    diff = _differences(treatment, control)
    if margin <= 0:
        raise ValueError("margin must be positive")
    k = len(diff)
    mean, sd = diff.mean(), diff.std(ddof=1)
    error = sd / np.sqrt(k)
    lower = (mean + margin) / error
    upper = (mean - margin) / error
    p_lower = float(stats.t.sf(lower, k - 1))
    p_upper = float(stats.t.cdf(upper, k - 1))
    p = max(p_lower, p_upper)
    return dict(
        test="tost_equivalence",
        margin=float(margin),
        p_value=p,
        p_lower=p_lower,
        p_upper=p_upper,
        mean_difference=float(mean),
        sd_difference=float(sd),
        draws=k,
        equivalent=bool(p < ALPHA),
        assumption="normality, as for the paired t-test",
    )


def mdes(treatment, control, alpha=ALPHA, power=POWER):
    """Minimum detectable effect size for this paired design.

    Uses the observed standard deviation of the paired difference as the
    estimate of the design's noise. The returned value is the smallest true mean
    difference this many draws could detect with the stated power; a measured
    effect well below it is uninformative rather than null, and the draw count
    required to reach a given effect follows from the same formula.
    """
    diff = _differences(treatment, control)
    k = len(diff)
    sd = diff.std(ddof=1)
    multiplier = stats.t.ppf(1 - alpha / 2, k - 1) + stats.t.ppf(power, k - 1)
    detectable = multiplier * sd / np.sqrt(k)
    observed = abs(diff.mean())
    needed = np.ceil((multiplier * sd / observed) ** 2) if observed > 0 else np.inf
    return dict(
        test="mdes",
        alpha=alpha,
        power=power,
        draws=k,
        sd_difference=float(sd),
        detectable_difference=float(detectable),
        observed_difference=float(diff.mean()),
        draws_for_observed_effect=float(needed),
        assumption="observed paired SD estimates the design's noise",
    )


def randomization(observed_difference, null_differences):
    """Randomization inference against a distribution of scrambled-proxy effects.

    The null here is stronger than "this planner does nothing": it is "this
    planner does no better than one handed a signal with the same marginal
    distribution and no county-level content". Each entry of ``null_differences``
    is one permutation's mean paired reduction against the same baseline. The
    p-value is the usual one-sided plus-one estimator, which is valid for any
    finite number of permutations.

    This is the test that distinguishes a real information effect from the
    mechanical benefit of spreading a heterogeneous dose at all.
    """
    null = np.asarray(null_differences, dtype=float)
    if null.ndim != 1 or len(null) < 2:
        raise ValueError("null_differences must hold at least two permutations")
    observed = float(observed_difference)
    count = int((null >= observed).sum())
    return dict(
        test="randomization",
        p_value=float((1 + count) / (1 + len(null))),
        observed_difference=observed,
        permutations=int(len(null)),
        null_mean=float(null.mean()),
        null_sd=float(null.std(ddof=1)),
        null_max=float(null.max()),
        at_or_above_observed=count,
        percentile=float(100 * (null < observed).mean()),
        assumption="permutations exchangeable under the no-information null",
    )


def state_sign_flip_randomization(
    treatment, control, clusters=None, replicates=10000, seed=20201207
):
    """Two-sided cluster-level sign-flip randomization test.

    Each cluster's mean difference is multiplied by an independent Rademacher
    sign and the cluster means are averaged, giving the sampling distribution
    of the statistic under the null that the sign of a cluster's effect is
    exchangeable. When cluster labels are not supplied, paired draws are the
    units.

    This is NOT a wild cluster bootstrap-t (Cameron, Gelbach and Miller): the
    statistic is not studentized and no null-imposed restricted estimator is
    used, so it has no refinement properties and gives no confidence interval.
    null_low and null_high are quantiles of the NULL distribution, not
    an interval around the estimate -- use clustered_equivalence for a
    cluster-robust interval. The earlier name of this function and of its
    reported test field said bootstrap; both were wrong.
    """
    treatment = np.asarray(treatment, dtype=float)
    control = np.asarray(control, dtype=float)
    if treatment.ndim == 2 and control.shape == treatment.shape:
        diff = control - treatment
        units = diff.mean(axis=0)
        rng = np.random.default_rng(seed)
        observed = abs(diff.mean())
        weights = rng.choice([-1.0, 1.0], size=(replicates, len(units)))
        bootstrap = weights @ units / len(units)
        extreme = int((np.abs(bootstrap) >= observed - 1e-12).sum())
        return dict(
            test="state_sign_flip_randomization",
            p_value=float((1 + extreme) / (1 + replicates)),
            replicates=int(replicates),
            mean_difference=float(diff.mean()),
            null_low=float(np.quantile(bootstrap, 0.025)),
            null_high=float(np.quantile(bootstrap, 0.975)),
            clusters=int(len(units)),
            assumption="cluster-level Rademacher weights exchange sign",
        )
    diff = _differences(treatment, control)
    rng = np.random.default_rng(seed)
    if clusters is None:
        units = diff
    else:
        clusters = np.asarray(clusters)
        if clusters.ndim != 1 or len(clusters) != len(diff):
            raise ValueError("clusters must be one-dimensional with one value per paired draw")
        units = np.array([diff[clusters == cluster].mean() for cluster in np.unique(clusters)])
    if len(units) < 2:
        raise ValueError("at least two cluster units are required")
    observed = abs(diff.mean())
    weights = rng.choice([-1.0, 1.0], size=(replicates, len(units)))
    bootstrap = weights @ units / len(units)
    extreme = int((np.abs(bootstrap) >= observed - 1e-12).sum())
    return dict(
        test="state_sign_flip_randomization",
        p_value=float((1 + extreme) / (1 + replicates)),
        replicates=int(replicates),
        mean_difference=float(diff.mean()),
        null_low=float(np.quantile(bootstrap, 0.025)),
        null_high=float(np.quantile(bootstrap, 0.975)),
        clusters=int(len(units)),
        assumption="cluster-level Rademacher weights exchange sign",
    )


def equivalence_bound(treatment, control, alpha=ALPHA):
    """The smallest margin at which equivalence holds, from paired draws.

    TOST at level ``alpha`` rejects "the effect exceeds m" exactly when the
    1 - 2*alpha interval for the mean difference lies inside (-m, +m). The
    smallest such m is therefore the larger absolute endpoint of that interval.
    Reporting the bound avoids choosing a margin after seeing the data, which
    is the main way equivalence testing gets abused: a reader can compare the
    bound to whatever threshold they consider decision-relevant.
    """
    diff = _differences(treatment, control)
    k = len(diff)
    half = stats.t.ppf(1 - alpha, k - 1) * diff.std(ddof=1) / np.sqrt(k)
    low, high = diff.mean() - half, diff.mean() + half
    return dict(
        test="equivalence_bound",
        level=1 - 2 * alpha,
        draws=k,
        mean_difference=float(diff.mean()),
        ci_low=float(low),
        ci_high=float(high),
        bound=float(max(abs(low), abs(high))),
        assumption="normality of the mean paired difference",
    )


def clustered_equivalence(
    treatment, control, replicates=10000, seed=20201207, alpha=ALPHA, margins=()
):
    """Cluster-robust equivalence bound, resampling clusters with replacement.

    ``treatment`` and ``control`` are (draws, clusters) arrays of outcomes
    accumulated within each cluster. Each cluster's mean difference over draws
    is one unit; the total effect is their sum. Clusters are resampled with
    replacement, which is the right unit here because the proxy varies mostly
    between states, and a percentile interval is taken.

    The bootstrap interval is primary: the per-cluster differences are strongly
    right-skewed, since a handful of large states dominate the total, so a
    normal-theory interval understates the tails. The t-interval is reported
    alongside as a check, not as the answer.
    """
    treatment = np.asarray(treatment, dtype=float)
    control = np.asarray(control, dtype=float)
    if treatment.shape != control.shape or treatment.ndim != 2:
        raise ValueError("treatment and control must be (draws, clusters) arrays")
    units = (control - treatment).mean(axis=0)
    groups = len(units)
    if groups < 3:
        raise ValueError("at least three clusters are required")
    total = float(units.sum())
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, groups, size=(replicates, groups))
    bootstrap = units[picks].sum(axis=1)
    low, high = np.quantile(bootstrap, [alpha, 1 - alpha])
    spread = units.std(ddof=1) * np.sqrt(groups)
    half = stats.t.ppf(1 - alpha, groups - 1) * spread
    record = dict(
        test="clustered_equivalence",
        level=1 - 2 * alpha,
        clusters=groups,
        replicates=int(replicates),
        total_difference=total,
        ci_low=float(low),
        ci_high=float(high),
        bound=float(max(abs(low), abs(high))),
        t_ci_low=float(total - half),
        t_ci_high=float(total + half),
        t_bound=float(max(abs(total - half), abs(total + half))),
        assumption="clusters exchangeable and resampled with replacement",
    )
    for margin in margins:
        inside = float(np.mean((bootstrap > -margin) & (bootstrap < margin)))
        record[f"equivalent_at_{margin:g}"] = bool(record["bound"] < margin)
        record[f"inside_fraction_at_{margin:g}"] = inside
    return record


def battery(treatment, control, *, margin=None, null_differences=None, label=""):
    """Run every applicable test on one contrast and return a list of records."""
    results = [
        paired_t(treatment, control),
        wilcoxon(treatment, control),
        sign_test(treatment, control),
        sign_flip(treatment, control),
        mdes(treatment, control),
    ]
    if margin is not None:
        results.append(equivalence(treatment, control, margin))
    if null_differences is not None:
        diff = _differences(treatment, control)
        results.append(randomization(diff.mean(), null_differences))
    for record in results:
        record["contrast"] = label
    return results


def _optimize_scramble(truth, replay, seed, dose, epidemic_only):
    plan = planner(replay, ITERATIONS)
    response = scramble(truth, seed, alignment=0.0)
    return plan(response, (epidemic_only,), dose=dose)


def _evaluate_schedule(schedule, truth, replay, state_index, seed_offset):
    infections = []
    state_totals = []
    for seed in range(TRIAL_SEED + seed_offset, TRIAL_SEED + seed_offset + DRAWS):
        uniforms = uniform_draws(replay, seed)
        s = replay.s.astype(np.int64)
        i = replay.i.astype(np.int64)
        initial = s.sum()
        initial_states = np.bincount(state_index, weights=s)
        weekly_beta = np.broadcast_to(np.asarray(replay.beta, dtype=float), (replay.weeks,))
        for day, (u_new, u_recovered) in enumerate(uniforms):
            week = day // 7
            h = force(
                i,
                replay.n,
                truth,
                schedule[week],
                replay.matrices[week],
                weekly_beta[week],
                replay.mobility,
                "recipient",
            )
            new = binom.ppf(u_new, s, -np.expm1(-h)).astype(np.int64)
            recovered = binom.ppf(u_recovered, i, RECOVERY_PROBABILITY).astype(np.int64)
            s -= new
            i += new - recovered
        infections.append(int(initial - s.sum()))
        state_totals.append(initial_states - np.bincount(state_index, weights=s))
    return np.asarray(infections), np.asarray(state_totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-baseline", type=float, default=3500000)
    parser.add_argument("--scrambles", type=int, default=20)
    # Each worker is a spawned process that re-imports numpy, scipy, pandas and
    # sklearn and receives its own copy of the replay, so the ceiling is memory,
    # not cores. Four is safe on a 16 GB machine; raise it if RAM allows.
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    parser.add_argument("--out", type=Path, default=Path("outputs/phase1_paired_tests"))
    args = parser.parse_args()
    if not np.isfinite(args.target_baseline) or args.target_baseline <= 0:
        parser.error("--target-baseline must be positive and finite")
    if args.scrambles < 2:
        parser.error("--scrambles must be at least 2")

    replay = load_replay()
    truth = masking_truth(replay.fips)
    dose = budget_for_target(replay, truth, args.target_baseline)
    plan = planner(replay, ITERATIONS)

    flat = np.full(len(replay.n), 0.5)
    epidemic_only = plan(flat, dose=dose)
    state_mean = state_mean_response(truth, replay.n, replay.fips)
    state_plan = plan(state_mean, [epidemic_only], dose=dose)
    features = svi_features(replay.fips, replay.n)
    predicted = predict(truth, features, replay.states)
    county_predictor = plan(predicted, [epidemic_only, state_plan], dose=dose)
    exact = plan(truth, [epidemic_only, state_plan, county_predictor], dose=dose)

    plans = {
        "epidemic_only": epidemic_only,
        "state_mean": state_plan,
        "county_predictor": county_predictor,
        "exact_county_scores": exact,
    }
    for schedule in plans.values():
        np.testing.assert_allclose(schedule @ replay.n, dose * replay.n.sum(), rtol=1e-8)

    scramble_seeds = [2020000 + index for index in range(args.scrambles)]
    scrambled_plans = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_optimize_scramble, truth, replay, seed, dose, epidemic_only): seed
            for seed in scramble_seeds
        }
        for future in as_completed(futures):
            seed = futures[future]
            try:
                scrambled_plans[seed] = future.result()
            except BrokenProcessPool as failure:
                raise SystemExit(
                    f"a scramble worker died before finishing seed {seed}. This is "
                    f"almost always memory pressure: {args.workers} workers each hold "
                    f"their own copy of the replay. Rerun with fewer, e.g. "
                    f"--workers 2."
                ) from failure

    state_index = pd.factorize(np.asarray(replay.states))[0]
    records = []
    state_records = []
    results = {}
    state_totals = {}
    for label, schedule in plans.items():
        infections, totals = _evaluate_schedule(schedule, truth, replay, state_index, 0)
        records.append(
            pd.DataFrame(
                {
                    "seed": range(TRIAL_SEED, TRIAL_SEED + DRAWS),
                    "policy": label,
                    "infections": infections,
                }
            )
        )
        state_records.append(pd.DataFrame(totals))
        state_totals[label] = totals
        results[label] = infections

    null_results = {}
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_evaluate_schedule, schedule, truth, replay, state_index, 0): seed
            for seed, schedule in scrambled_plans.items()
        }
        for future in as_completed(futures):
            seed = futures[future]
            infections, totals = future.result()
            null_results[seed] = infections

    trials = pd.concat(records, ignore_index=True)
    wide = trials.pivot(index="seed", columns="policy", values="infections")
    summary = wide.mean().rename("mean_infections").rename_axis("policy").reset_index()
    summary["fewer_than_epidemic_only_pct"] = 100 * (
        1
        - summary.mean_infections
        / summary.loc[summary.policy == "epidemic_only", "mean_infections"].iloc[0]
    )

    control = results["epidemic_only"]
    inference = []
    margin = abs(
        summary.loc[summary.policy == "exact_county_scores", "mean_infections"].iloc[0]
        - summary.loc[summary.policy == "epidemic_only", "mean_infections"].iloc[0]
    )
    null_diffs = np.asarray(
        [control.mean() - infections.mean() for infections in null_results.values()]
    )
    for label in ("state_mean", "county_predictor", "exact_county_scores"):
        inference.extend(
            battery(
                results[label], control, margin=margin, null_differences=null_diffs, label=label
            )
        )
        inference.append(
            state_sign_flip_randomization(
                state_totals[label],
                state_totals["epidemic_only"],
                replicates=args.bootstrap_replicates,
                seed=20201207,
            )
            | {"contrast": label}
        )

    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "summary.csv", index=False)
    trials.to_csv(args.out / "trials.csv", index=False)
    pd.DataFrame(inference).to_json(args.out / "inference.json", orient="records", indent=2)
    pd.DataFrame(
        {
            "seed": scramble_seeds,
            "mean_infections": [null_results[seed].mean() for seed in scramble_seeds],
        }
    ).to_csv(args.out / "scrambled_controls.csv", index=False)
    np.savez_compressed(
        args.out / "plans.npz",
        fips=replay.fips,
        epidemic_only=epidemic_only,
        state_mean=state_plan,
        county_predictor=county_predictor,
        exact_county_scores=exact,
    )
    (args.out / "manifest.json").write_text(
        json.dumps(
            dict(
                counties=len(replay.n),
                weekly_dose=dose,
                target_baseline=args.target_baseline,
                paired_draws=DRAWS,
                scramble_seeds=scramble_seeds,
                scramble_alignment=0.0,
                bootstrap_replicates=args.bootstrap_replicates,
                wild_cluster_units="states",
                calibration_overlap=True,
            ),
            indent=2,
        )
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
