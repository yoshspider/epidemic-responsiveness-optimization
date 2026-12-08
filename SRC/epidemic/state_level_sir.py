"""Genuinely state-level SIR replay, mobility aggregation, refit, and planning."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import brentq
from scipy.stats import binom

from .replay_inputs import (
    DRAWS,
    ITERATIONS,
    TRIAL_SEED,
    budget_for_target,
    load_replay,
    masking_truth,
    planner,
    simulate,
    uniform_draws,
)
from .responsiveness_mechanisms import RECOVERY_PROBABILITY, force


@dataclass
class StateReplay:
    """The county replay aggregated to states, with its own refitted transmission.

    ``beta`` is a placeholder on construction; ``refit_weekly_beta`` fills it.
    """

    n: np.ndarray
    s: np.ndarray
    i: np.ndarray
    states: list
    county_index: np.ndarray
    matrices: list
    beta: np.ndarray
    mobility: float

    @property
    def weeks(self):
        return len(self.matrices)


def aggregate_counties(replay):
    """Aggregate counties to states, weighting mobility by destination population.

        M_state = diag(1 / n_state) @ (A @ diag(n_county)) @ M @ A.T

    where ``A`` is the states-by-counties incidence matrix. This is the single
    implementation: ``state_resolution`` imports it rather than keeping a copy,
    because a second copy of this arithmetic is how the population-blind
    version survived as long as it did.
    """
    states = [code[:2] for code in replay.fips]
    labels, codes = pd.factorize(np.asarray(states), sort=True)
    a = sparse.coo_matrix(
        (np.ones(len(replay.n)), (labels, np.arange(len(replay.n)))),
        shape=(len(codes), len(replay.n)),
    ).tocsr()
    n = np.asarray(a @ replay.n).ravel()
    s = np.asarray(a @ replay.s).ravel()
    i = np.asarray(a @ replay.i).ravel()

    # The county matrices are destination-row-normalized, so each row sums to
    # one regardless of county size. Summing rows unweighted would give a
    # 169-person county the same influence on its state's inflow profile as a
    # 4.7-million-person one, overweighting rural mobility in the coupling term.
    # Weighting the destination side by county population and renormalizing by
    # state population leaves the rows summing to one by construction.
    weighted = a @ sparse.diags(replay.n)
    inverse = sparse.diags(np.divide(1, n, out=np.zeros_like(n), where=n > 0))
    matrices = []
    for matrix in replay.matrices:
        state_matrix = (inverse @ weighted @ matrix @ a.T).tocsr()
        rows = np.asarray(state_matrix.sum(axis=1)).ravel()
        if not np.allclose(rows[rows > 0], 1, atol=1e-6):
            state_matrix = (
                sparse.diags(np.divide(1, rows, out=np.zeros_like(rows), where=rows > 0))
                @ state_matrix
            )
        matrices.append(state_matrix.tocsr())
    # np.zeros, not np.empty: an uninitialized placeholder means a caller that
    # forgets refit_weekly_beta runs on whatever was in that memory, silently.
    # Zeros instead produce an obviously dead epidemic.
    return StateReplay(
        n=n,
        s=s,
        i=i,
        states=list(codes),
        county_index=labels,
        matrices=matrices,
        beta=np.zeros(len(matrices)),
        mobility=replay.mobility,
    )


def refit_weekly_beta(state_replay, reports=Path("data/transformed/nyt_daily_reports.csv")):
    reports = pd.read_csv(reports, dtype={"fips": str}, parse_dates=["date"])
    s = state_replay.s.copy()
    i = state_replay.i.copy()
    beta = []
    dates = pd.date_range("2020-09-07", periods=12, freq="7D")

    for week, start in enumerate(dates):
        end = start + pd.Timedelta(days=6)
        week_reports = reports[
            reports.date.between(start, end)
            & reports.negative_revision.eq(False)
            & reports.date_gap.eq(False)
            & reports.reported_incidence.ge(0)
        ].copy()
        week_reports["state"] = week_reports.fips.str[:2]
        target = (
            week_reports.assign(state=week_reports.fips.str[:2])
            .groupby("state")
            .reported_incidence.sum()
            .reindex(state_replay.states, fill_value=0)
            .sum()
        )
        matrix = state_replay.matrices[week]

        def forecast(rate):
            susceptible = s.copy()
            infected = i.copy()
            total_new = 0.0
            for _ in range(7):
                prevalence = infected / state_replay.n
                hazard = rate * (
                    (1 - state_replay.mobility) * prevalence
                    + state_replay.mobility * (matrix @ prevalence)
                )
                new = susceptible * -np.expm1(-hazard)
                susceptible -= new
                infected += new - RECOVERY_PROBABILITY * infected
                total_new += new.sum()
            return total_new

        rate = brentq(lambda value: forecast(value) - target, 0, 1.5)
        beta.append(rate)

        susceptible = s.copy()
        infected = i.copy()
        for _ in range(7):
            prevalence = infected / state_replay.n
            hazard = rate * (
                (1 - state_replay.mobility) * prevalence
                + state_replay.mobility * (matrix @ prevalence)
            )
            new = susceptible * -np.expm1(-hazard)
            susceptible -= new
            infected += new - RECOVERY_PROBABILITY * infected
        s, i = susceptible, infected
    state_replay.beta = np.asarray(beta)
    return state_replay


def state_truth(truth, replay, state_replay):
    numerator = np.bincount(state_replay.county_index, weights=np.asarray(truth) * replay.n)
    denominator = np.bincount(state_replay.county_index, weights=replay.n)
    return numerator / denominator


def simulate_state(schedule, truth, state_replay, seed):
    s = state_replay.s.astype(np.int64)
    i = state_replay.i.astype(np.int64)
    initial = s.sum()
    uniforms = np.random.default_rng(seed).random(
        (7 * len(state_replay.matrices), 2, len(state_replay.n))
    )
    uniforms = np.maximum(uniforms, np.finfo(float).tiny)
    for day, (u_new, u_recovered) in enumerate(uniforms):
        week = day // 7
        h = force(
            i,
            state_replay.n,
            truth,
            schedule[week],
            state_replay.matrices[week],
            state_replay.beta[week],
            state_replay.mobility,
            "recipient",
        )
        new = binom.ppf(u_new, s, -np.expm1(-h)).astype(np.int64)
        recovered = binom.ppf(u_recovered, i, RECOVERY_PROBABILITY).astype(np.int64)
        s -= new
        i += new - recovered
    return int(initial - s.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-baseline", type=float, default=3500000)
    parser.add_argument("--out", type=Path, default=Path("outputs/state_level_sir"))
    args = parser.parse_args()

    replay = load_replay()
    truth_county = masking_truth(replay.fips)
    state_replay = refit_weekly_beta(aggregate_counties(replay))
    truth_state = state_truth(truth_county, replay, state_replay)

    dose = budget_for_target(replay, truth_county, args.target_baseline)
    state_plan = planner(state_replay, ITERATIONS)
    flat = np.full(len(state_replay.n), 0.5)
    epidemic_state = state_plan(flat, dose=dose)
    truth_state_plan = state_plan(truth_state, [epidemic_state], dose=dose)
    np.testing.assert_allclose(
        truth_state_plan @ state_replay.n,
        dose * state_replay.n.sum(),
        rtol=1e-8,
    )

    county_epidemic = epidemic_state[:, state_replay.county_index]
    county_truth = truth_state_plan[:, state_replay.county_index]
    records = []
    for label, schedule in (
        ("epidemic_state_model", county_epidemic),
        ("state_responsiveness_state_model", county_truth),
    ):
        infections = []
        for seed in range(TRIAL_SEED, TRIAL_SEED + DRAWS):
            infections.append(simulate(schedule, truth_county, replay, uniform_draws(replay, seed)))
        records.append(
            pd.DataFrame(
                {
                    "seed": range(TRIAL_SEED, TRIAL_SEED + DRAWS),
                    "policy": label,
                    "infections": infections,
                }
            )
        )

        state_trials = []
        state_schedule = epidemic_state if label.startswith("epidemic") else truth_state_plan
        for seed in range(TRIAL_SEED, TRIAL_SEED + DRAWS):
            state_trials.append(simulate_state(state_schedule, truth_state, state_replay, seed))
        records.append(
            pd.DataFrame(
                {
                    "seed": range(TRIAL_SEED, TRIAL_SEED + DRAWS),
                    "policy": f"{label}_direct_state",
                    "infections": state_trials,
                }
            )
        )

    trials = pd.concat(records, ignore_index=True)
    summary = trials.groupby("policy").infections.mean().rename("mean_infections").reset_index()
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "summary.csv", index=False)
    trials.to_csv(args.out / "trials.csv", index=False)
    np.savez_compressed(
        args.out / "plans.npz",
        fips=replay.fips,
        state_epidemic=epidemic_state,
        state_responsiveness=truth_state_plan,
        county_epidemic=county_epidemic,
        county_responsiveness=county_truth,
    )
    (args.out / "manifest.json").write_text(
        json.dumps(
            dict(
                states=len(state_replay.n),
                counties=len(replay.n),
                weekly_dose=dose,
                target_baseline=args.target_baseline,
                weekly_beta=state_replay.beta.tolist(),
                mobility_share=state_replay.mobility,
                paired_draws=DRAWS,
                aggregation="A.T @ M @ A, row-normalized",
                truth="population-weighted state mean of county masking ranks",
            ),
            indent=2,
        )
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
