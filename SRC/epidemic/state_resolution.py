"""Separating belief resolution, action resolution, and model resolution.

"Does this need county resolution?" is three questions, and collapsing them
answers none of them:

    belief    which counties the planner believes are responsive
    action    at what granularity the budget can actually be differentiated
    model     at what granularity the epidemic itself is simulated

Phase 1 coarsened only the belief (``state_mean``: county actions, county SIR,
a state-constant response). This module adds the other two steps, so the chain

    epidemic_only -> state_mean -> state_action -> state_model

attributes the oracle's advantage to a specific kind of resolution rather than
to "county detail" in the aggregate. The claim that county-level planning is
necessary is a claim about the action; the claim that a county SIR is necessary
is a claim about the model. They can come apart, and only the first is what a
responsiveness proxy would be used for.

Every arm is scored the same way: broadcast to counties, simulated in the
county model against county-level truth, on the same sixteen common random
numbers, with infections accumulated by state for the clustered test.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import logit
from scipy.stats import binom

from .paired_tests import battery, state_sign_flip_randomization
from .replay_inputs import (
    DRAWS,
    ITERATIONS,
    REFERENCE,
    TRIAL_SEED,
    budget_for_target,
    load_replay,
    masking_truth,
    planner,
    state_mean_response,
    uniform_draws,
)
from .responsiveness_mechanisms import RECOVERY_PROBABILITY, allocate, force, objective
from .state_level_sir import aggregate_counties  # single implementation

WEEKS = pd.date_range("2020-09-07", periods=12, freq="7D")


def _advance(state, rate, matrix, n, mobility, days=7):
    s, i = state
    s, i = s.copy(), i.copy()
    total = 0.0
    for _ in range(days):
        prevalence = i / n
        hazard = rate * ((1 - mobility) * prevalence + mobility * (matrix @ prevalence))
        new = s * -np.expm1(-hazard)
        s -= new
        i += new - RECOVERY_PROBABILITY * i
        total += new.sum()
    return (s, i), total


def refit_weekly_beta(
    state_replay,
    reports=Path("data/transformed/nyt_daily_reports.csv"),
    county_fit=Path("outputs/weekly_case_calibration/weekly_tracking_fit.csv"),
):
    """Refit one weekly transmission rate per week to the same national targets.

    The county calibration fits each week's rate to the national total over the
    county-days it considers valid. The state model must hit the *same* targets
    or its infection totals are not comparable, so the county fit's ``observed``
    column is used directly as the target rather than recomputed from a filter
    that might not match. The recomputed value is reported alongside so any
    divergence is visible instead of silent.
    """
    frame = pd.read_csv(reports, dtype={"fips": str}, parse_dates=["date"])
    frame = frame[
        frame.negative_revision.eq(False)
        & frame.date_gap.eq(False)
        & frame.reported_incidence.ge(0)
    ]
    county = pd.read_csv(county_fit)
    state = (state_replay.s.copy(), state_replay.i.copy())
    beta, audit = [], []
    for week, start in enumerate(WEEKS):
        window = frame[frame.date.between(start, start + pd.Timedelta(days=6))]
        recomputed = float(window.reported_incidence.sum())
        target = float(county.observed.iloc[week])
        rate = brentq(
            lambda value: (
                _advance(
                    state, value, state_replay.matrices[week], state_replay.n, state_replay.mobility
                )[1]
                - target
            ),
            0,
            1.5,
        )
        state, fitted = _advance(
            state, rate, state_replay.matrices[week], state_replay.n, state_replay.mobility
        )
        beta.append(rate)
        audit.append(
            dict(
                week=str(start.date()),
                beta_state=rate,
                beta_county=float(county.beta.iloc[week]),
                target=target,
                recomputed_target=recomputed,
                fitted=fitted,
            )
        )
    state_replay.beta = np.asarray(beta)
    return state_replay, pd.DataFrame(audit)


def state_action_optimize(replay, response, index, groups, dose, iterations=ITERATIONS):
    """Optimize a state-constant per-capita allocation inside the county model.

    The decision variable is one per-capita dose per state per week; the
    epidemic is still simulated at county resolution. The gradient with respect
    to a state's dose is the sum of its counties' gradients, because each
    county's dose is that state's dose. Budget feasibility is inherited from the
    state-level projection: sum_c n_c d_c = sum_S d_S n_S = dose * N.
    """
    n_state = np.bincount(index, weights=replay.n, minlength=groups)
    shape = (replay.weeks, groups)
    best = [np.inf, None]

    def value_gradient(z):
        state_dose = allocate(z.reshape(shape), n_state, dose)
        county_dose = state_dose[:, index]
        value, grad = objective(
            county_dose,
            replay.n,
            replay.s,
            replay.i,
            response,
            replay.matrices,
            replay.beta,
            replay.mobility,
            "recipient",
        )
        if value < best[0]:
            best[:] = [value, county_dose.copy()]
        aggregated = np.stack(
            [
                np.bincount(index, weights=grad[week], minlength=groups)
                for week in range(replay.weeks)
            ]
        )
        tangent = state_dose * (1 - state_dose / 8)
        derivative = tangent * (
            aggregated
            - n_state[None, :]
            * (aggregated * tangent).sum(axis=1)[:, None]
            / (n_state[None, :] * tangent).sum(axis=1)[:, None]
        )
        return value / 1e6, derivative.ravel() / 1e6

    start = logit(np.clip(np.full(shape, dose) / 8, 1e-7, 1 - 1e-7)).ravel()
    minimize(
        value_gradient,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=[(-18, 18)] * int(np.prod(shape)),
        options={"maxiter": iterations, "maxls": 20, "maxcor": 8, "ftol": 1e-10, "gtol": 1e-7},
    )
    if best[1] is None:
        raise ValueError("state-action optimization produced no feasible schedule")
    np.testing.assert_allclose(best[1] @ replay.n, dose * replay.n.sum(), rtol=1e-8)
    return best[1]


def simulate_by_state(schedule, truth, replay, uniforms, index, groups):
    """One county-model realization, returning infections accumulated by state."""
    s, i = replay.s.astype(np.int64), replay.i.astype(np.int64)
    initial = s.copy()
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
    return np.bincount(index, weights=(initial - s).astype(float), minlength=groups)


#: Each arm is (belief, action, model). Beliefs are flat (no responsiveness
#: information), state (population-weighted state means), or county (the true
#: county scores). A county belief is not representable in the state model,
#: where aggregating county truth *is* the state mean, so that cell is absent.
ARMS = {
    "epidemic_only": ("flat", "county", "county"),
    "state_mean": ("state", "county", "county"),
    "exact_county_scores": ("county", "county", "county"),
    "state_action_flat": ("flat", "state", "county"),
    "state_action_state": ("state", "state", "county"),
    "state_action_county": ("county", "state", "county"),
    "state_model_flat": ("flat", "state", "state"),
    "state_model_state": ("state", "state", "state"),
}

#: Every contrast varies exactly one factor and holds the other two fixed, so
#: each number is attributable. Comparing arms that differ in two factors at
#: once -- as an earlier version of this module did -- confounds them and the
#: result cannot be quoted.
CONTRASTS = [
    ("belief: flat -> state", "state_mean", "epidemic_only"),
    ("belief: state -> county", "exact_county_scores", "state_mean"),
    ("belief: flat -> state", "state_action_state", "state_action_flat"),
    ("belief: state -> county", "state_action_county", "state_action_state"),
    ("belief: flat -> state", "state_model_state", "state_model_flat"),
    ("action: county -> state", "state_action_flat", "epidemic_only"),
    ("action: county -> state", "state_action_state", "state_mean"),
    ("action: county -> state", "state_action_county", "exact_county_scores"),
    ("model: county -> state", "state_model_flat", "state_action_flat"),
    ("model: county -> state", "state_model_state", "state_action_state"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-baseline", type=float, default=3500000.0)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--out", type=Path, default=Path("outputs/phase2_state_resolution"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    replay = load_replay()
    truth = masking_truth(replay.fips)
    state_replay, audit = refit_weekly_beta(aggregate_counties(replay))
    audit.to_csv(args.out / "beta_comparability.csv", index=False)
    drift = (audit.beta_state / audit.beta_county - 1).abs().max()
    print(audit.to_string(index=False), flush=True)
    print(f"\nmax |beta_state/beta_county - 1| = {drift:.4f}", flush=True)
    print(
        f"max target divergence = {(audit.recomputed_target / audit.target - 1).abs().max():.4f}\n",
        flush=True,
    )

    index, groups = state_replay.county_index, len(state_replay.n)
    dose = budget_for_target(replay, truth, args.target_baseline)
    print(f"dose {dose:.11f}\n", flush=True)

    county_plan = planner(replay, args.iterations)
    state_plan = planner(state_replay, args.iterations)
    flat_county = np.full(len(replay.n), REFERENCE)
    flat_state = np.full(groups, REFERENCE)
    # The county belief is the true county scores; the state belief is their
    # population-weighted state mean, which is also what aggregating county
    # truth gives the state model, so the two families stay comparable.
    county_beliefs = {
        "flat": flat_county,
        "state": state_mean_response(truth, replay.n, replay.fips),
        "county": truth,
    }
    state_beliefs = {
        "flat": flat_state,
        "state": np.bincount(index, weights=truth * replay.n) / state_replay.n,
    }

    schedules = {}
    for arm, (belief, action, model) in ARMS.items():
        print(f"solving {arm} (belief={belief}, action={action}, model={model})", flush=True)
        if model == "state":
            schedules[arm] = state_plan(state_beliefs[belief], (), dose=dose)[:, index]
        elif action == "state":
            schedules[arm] = state_action_optimize(
                replay, county_beliefs[belief], index, groups, dose, args.iterations
            )
        else:
            schedules[arm] = county_plan(county_beliefs[belief], (), dose=dose)
    for label, schedule in schedules.items():
        np.testing.assert_allclose(
            schedule @ replay.n,
            dose * replay.n.sum(),
            rtol=1e-8,
            err_msg=f"{label} violates the budget",
        )

    arms = list(schedules)
    per_state = {arm: np.empty((DRAWS, groups)) for arm in arms}
    totals = {arm: np.empty(DRAWS) for arm in arms}
    for draw, seed in enumerate(range(TRIAL_SEED, TRIAL_SEED + DRAWS)):
        uniforms = uniform_draws(replay, seed)
        for arm in arms:
            counts = simulate_by_state(schedules[arm], truth, replay, uniforms, index, groups)
            per_state[arm][draw] = counts
            totals[arm][draw] = counts.sum()
        print(
            f"draw {draw + 1}/{DRAWS} " + " ".join(f"{a}={totals[a][draw]:,.0f}" for a in arms),
            flush=True,
        )

    base = totals["epidemic_only"].mean()
    oracle_gap = base - totals["exact_county_scores"].mean()
    summary = pd.DataFrame(
        [
            dict(
                policy=arm,
                belief=ARMS[arm][0],
                action=ARMS[arm][1],
                model=ARMS[arm][2],
                mean_infections=float(totals[arm].mean()),
                gain=float(base - totals[arm].mean()),
                gain_pct=float(100 * (base - totals[arm].mean()) / base),
                share_of_oracle_pct=float(100 * (base - totals[arm].mean()) / oracle_gap),
            )
            for arm in arms
        ]
    )
    summary.to_csv(args.out / "summary.csv", index=False)

    records = []
    print(
        f"\n{'factor':26s} {'contrast':46s} {'difference':>12s} {'draw p':>9s} {'state p':>8s}",
        flush=True,
    )
    for factor, treatment, control in CONTRASTS:
        label = f"{treatment}_vs_{control}"
        held = [
            f"{name}={value}"
            for name, value in zip(("belief", "action", "model"), ARMS[treatment])
            if not factor.startswith(name)
        ]
        rows = battery(totals[treatment], totals[control], label=label)
        clustered = state_sign_flip_randomization(
            per_state[treatment], per_state[control], replicates=10000
        )
        clustered.update(
            contrast=label,
            test="state_sign_flip_randomization",
            factor=factor,
            holding=", ".join(held),
            total_difference=float((per_state[control] - per_state[treatment]).mean(axis=0).sum()),
        )
        clustered.pop("null_low", None)
        clustered.pop("null_high", None)
        for row in rows:
            row.update(factor=factor, holding=", ".join(held))
        rows.append(clustered)
        records.extend(rows)
        draw_p = next(r["p_value"] for r in rows if r["test"] == "sign_flip")
        print(
            f"{factor:26s} {label:46s} {clustered['total_difference']:>12,.0f} "
            f"{draw_p:>9.3g} {clustered['p_value']:>8.4f}",
            flush=True,
        )

    pd.DataFrame(records).to_csv(args.out / "inference.csv", index=False)
    (args.out / "inference.json").write_text(json.dumps(records, indent=1))
    trials = pd.DataFrame({a: totals[a] for a in arms})
    trials.insert(0, "seed", range(TRIAL_SEED, TRIAL_SEED + DRAWS))
    trials.to_csv(args.out / "trials.csv", index=False)
    np.savez_compressed(args.out / "plans.npz", fips=replay.fips, **schedules)
    np.savez_compressed(
        args.out / "per_state_infections.npz",
        states=np.asarray(state_replay.states, dtype="U2"),
        **{a: per_state[a] for a in arms},
    )
    (args.out / "manifest.json").write_text(
        json.dumps(
            dict(
                counties=len(replay.n),
                states=groups,
                weekly_dose=dose,
                target_baseline=args.target_baseline,
                iterations=args.iterations,
                starts="cold",
                paired_draws=DRAWS,
                oracle_gap=float(oracle_gap),
                beta_drift_max=float(drift),
                mobility_share=replay.mobility,
                aggregation="diag(1/n_state) @ (A @ diag(n_county)) @ M @ A.T",
            ),
            indent=2,
        )
    )
    print("\n" + summary.to_string(index=False), flush=True)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
