"""Stage 2: is the metapopulation coupling identified, and does the headline survive?

Part A profiles held-out county-day RMSE over the mobility share and bootstraps
the jointly fitted share with states as clusters, to get an identified interval.

Part B re-solves the headline arms at four mobility shares. The weekly
transmission rates are refit at each share by the same brentq-to-national-total
procedure the project uses, because the published rates were fitted at
m = 0.4314 and would describe a different epidemic at m = 0. The intervention
budget is held at the production dose throughout and each share is compared
against its own epidemic-only baseline, so only one thing moves at a time.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import brentq, least_squares

#: The repository root. Defaults to this script's parent directory so the
#: script runs as `python analysis/<name>.py` from anywhere; an explicit path
#: may still be passed as the first argument.
ROOT = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1])
if not (ROOT / "epidemic").is_dir():
    raise SystemExit(f"{ROOT} is not the repository root: no epidemic/ package")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from epidemic.paired_tests import battery, clustered_equivalence, state_sign_flip_randomization  # noqa: E402
from epidemic.replay_inputs import (DRAWS, ITERATIONS, REFERENCE, TRIAL_SEED,  # noqa: E402
                                    Replay, masking_truth, planner,
                                    state_mean_response, uniform_draws)
from epidemic.responsiveness_mechanisms import RECOVERY_PROBABILITY  # noqa: E402
from epidemic.state_resolution import simulate_by_state, state_action_optimize  # noqa: E402

OUT = ROOT / "outputs/stage2_mobility"
CALIBRATION = ROOT / "outputs/weekly_case_calibration"
WEEKS = pd.date_range("2020-09-07", periods=12, freq="7D")
TRAIN = 8
DOSE = 0.10712465128295336
GRID = np.round(np.arange(0, .61, .05), 2)
ARMS_AT = [0.0, 0.15, 0.248, 0.4314]


def build(counties, reports, n, matrices):
    counts = reports.pivot(index="date", columns="fips", values="cases").sort_index()
    counts = counts.reindex(columns=counties.fips).ffill().fillna(0)
    targets = reports.assign(target=reports.reported_incidence.where(
        reports.reported_incidence.ge(0) & ~reports.date_gap))
    targets = targets.pivot(index="date", columns="fips", values="target")
    periods = []
    for start, matrix in zip(WEEKS, matrices):
        recent = counts.loc[start - pd.Timedelta(days=1)].to_numpy()
        removed = counts.loc[start - pd.Timedelta(days=8)].to_numpy()
        valid = (recent >= removed) & (recent <= n) & (removed >= 0)
        cumulative = np.clip(recent, 0, n)
        infected = cumulative - np.clip(removed, 0, cumulative)
        observed = targets.reindex(index=pd.date_range(start, periods=7),
                                   columns=counties.fips).to_numpy(copy=True)
        observed[:, ~valid] = np.nan
        periods.append((n - cumulative, infected, matrix, observed))
    return periods


def forecast(period, local, coupled, n, state=None):
    s, i, matrix, _ = period
    s, i = (state[0].copy(), state[1].copy()) if state else (s.copy().astype(float),
                                                             i.copy().astype(float))
    daily = []
    for _ in range(7):
        prevalence = i / n
        hazard = local * prevalence + coupled * (matrix @ prevalence)
        new = s * -np.expm1(-hazard)
        i += new - i * RECOVERY_PROBABILITY
        s -= new
        daily.append(new)
    return np.asarray(daily), (s, i)


def residual_matrix(periods, total, share, n, subset):
    """Per-county-day Anscombe residuals, NaN where the county-week is invalid."""
    out = []
    for week in subset:
        period = periods[week]
        observed = period[-1]
        estimated = forecast(period, total * (1 - share), total * share, n)[0]
        out.append(np.sqrt(estimated + .375) - np.sqrt(observed + .375))
    return np.asarray(out)


def weighted_rmse(residuals, county_weight):
    mask = np.isfinite(residuals)
    weights = np.broadcast_to(county_weight, residuals.shape)
    numerator = np.nansum(np.where(mask, residuals ** 2 * weights, 0.))
    denominator = np.sum(np.where(mask, weights, 0.))
    return float(np.sqrt(numerator / denominator)) if denominator > 0 else np.nan


def fit_total(periods, share, n, county_weight, subset):
    def objective(parameters):
        residuals = residual_matrix(periods, parameters[0], share, n, subset)
        mask = np.isfinite(residuals)
        weights = np.broadcast_to(county_weight, residuals.shape)
        return (residuals[mask] * np.sqrt(weights[mask])).ravel()

    fit = least_squares(objective, [.2], bounds=(0, 1.5))
    return float(fit.x[0])


def fit_joint(periods, n, county_weight, subset):
    def objective(parameters):
        total = parameters[0] + parameters[1]
        share = parameters[1] / total if total > 0 else 0.
        residuals = residual_matrix(periods, total, share, n, subset)
        mask = np.isfinite(residuals)
        weights = np.broadcast_to(county_weight, residuals.shape)
        return (residuals[mask] * np.sqrt(weights[mask])).ravel()

    fit = least_squares(objective, [.17, .03], bounds=(0, 1.5))
    local, coupled = fit.x
    return float(coupled / (local + coupled)) if local + coupled > 0 else 0.


def refit_weekly(periods, share, n):
    """One rate per week to the national valid-county total, state carried forward."""
    rates, state = [], None
    for period in periods:
        observed = period[-1]
        valid = np.isfinite(observed).all(axis=0)
        target = observed[:, valid].sum()

        def replay(rate):
            return forecast(period, rate * (1 - share), rate * share, n, state=state)

        rate = brentq(lambda rate: replay(rate)[0][:, valid].sum() - target, 0, 1.5)
        _, state = replay(rate)
        rates.append(rate)
    return np.asarray(rates)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    counties = pd.read_csv(ROOT / "data/transformed/census_population_2019.csv",
                           dtype={"fips": str})
    reports = pd.read_csv(ROOT / "data/transformed/nyt_daily_reports.csv",
                          dtype={"fips": str}, parse_dates=["date"])
    counties = counties.loc[counties.fips.isin(reports.fips)].sort_values(
        "fips").reset_index(drop=True)
    n = counties.population.to_numpy(float)
    fips = counties.fips.to_numpy()
    matrices = [sparse.load_npz(CALIBRATION / f"mobility_{week}.npz") for week in range(12)]
    periods = build(counties, reports, n, matrices)
    index, labels = pd.factorize(np.asarray([code[:2] for code in fips]))
    groups = len(labels)
    ones = np.ones(len(n))
    train, holdout = range(TRAIN), range(TRAIN, 12)

    print("=== Stage 2A: holdout RMSE profile over the mobility share ===\n", flush=True)
    rows = []
    for share in GRID:
        total = fit_total(periods, share, n, ones, train)
        rows.append(dict(mobility_share=float(share), beta_total=total,
                         train_rmse=weighted_rmse(residual_matrix(
                             periods, total, share, n, train), ones),
                         holdout_rmse=weighted_rmse(residual_matrix(
                             periods, total, share, n, holdout), ones)))
        print(f"m={share:.2f}  beta_total {total:.5f}  "
              f"train {rows[-1]['train_rmse']:.5f}  holdout {rows[-1]['holdout_rmse']:.5f}",
              flush=True)
    profile = pd.DataFrame(rows)
    profile.to_csv(OUT / "mobility_profile.csv", index=False)
    best = profile.loc[profile.holdout_rmse.idxmin()]
    print(f"\nholdout-RMSE minimum at m={best.mobility_share:.2f} "
          f"({best.holdout_rmse:.5f}); at m=0 it is "
          f"{profile.holdout_rmse.iloc[0]:.5f} "
          f"({100 * (profile.holdout_rmse.iloc[0] / best.holdout_rmse - 1):.2f}% worse)",
          flush=True)

    print("\n=== Stage 2A: jointly fitted share, states resampled as clusters ===",
          flush=True)
    members = [np.flatnonzero(index == group) for group in range(groups)]
    rng = np.random.default_rng(20201207)
    replicates = 200
    draws = []
    for replicate in range(replicates):
        picks = rng.integers(0, groups, size=groups)
        weight = np.bincount(np.concatenate([members[pick] for pick in picks]),
                             minlength=len(n)).astype(float)
        draws.append(fit_joint(periods, n, weight, train))
        if (replicate + 1) % 50 == 0:
            print(f"  {replicate + 1}/{replicates} replicates", flush=True)
    draws = np.asarray(draws)
    point = fit_joint(periods, n, ones, train)
    low, high = np.quantile(draws, [.025, .975])
    includes_zero = bool(low <= 0.001)
    print(f"\njoint m-hat {point:.4f}  95% CI [{low:.4f}, {high:.4f}]  "
          f"replicates {replicates}", flush=True)
    print(f"interval includes zero: {includes_zero}", flush=True)
    pd.DataFrame(dict(replicate=range(replicates), m_hat=draws)).to_csv(
        OUT / "mobility_bootstrap.csv", index=False)

    print("\n=== Stage 2B: headline arms at four mobility shares ===", flush=True)
    truth = masking_truth(fips, ROOT / "data/raw")
    with np.load(CALIBRATION / "initial_replay.npz") as initial:
        s0, i0 = initial["s"], initial["i"]
    belief_state = state_mean_response(truth, n, fips)
    uniforms = [uniform_draws(Replay(n=n, s=s0, i=i0, fips=fips, matrices=matrices,
                                     beta=np.zeros(12), mobility=0.), seed)
                for seed in range(TRIAL_SEED, TRIAL_SEED + DRAWS)]
    summaries, inference = [], []
    for share in ARMS_AT:
        beta = refit_weekly(periods, share, n)
        replay = Replay(n=n, s=s0, i=i0, fips=fips, matrices=matrices,
                        beta=beta, mobility=share)
        print(f"\nm={share}: refit beta {beta.min():.4f}-{beta.max():.4f}, "
              f"implied R0 {beta.min() / -np.expm1(-1/7):.3f}-"
              f"{beta.max() / -np.expm1(-1/7):.3f}", flush=True)
        plan = planner(replay, ITERATIONS)
        schedules = {}
        for arm, belief in (("epidemic_only", np.full(len(n), REFERENCE)),
                            ("state_mean", belief_state),
                            ("exact_county_scores", truth)):
            print(f"  solving {arm}", flush=True)
            schedules[arm] = plan(belief, (), dose=DOSE)
        for arm, belief in (("state_action_state", belief_state),
                            ("state_action_county", truth)):
            print(f"  solving {arm}", flush=True)
            schedules[arm] = state_action_optimize(replay, belief, index, groups,
                                                   DOSE, ITERATIONS)
        per_state, totals = {}, {}
        for arm, schedule in schedules.items():
            counts = np.asarray([simulate_by_state(schedule, truth, replay, u, index, groups)
                                 for u in uniforms])
            per_state[arm], totals[arm] = counts, counts.sum(axis=1)
        base = totals["epidemic_only"].mean()
        for arm in schedules:
            gain = base - totals[arm].mean()
            summaries.append(dict(mobility_share=share, policy=arm,
                                  mean_infections=float(totals[arm].mean()),
                                  gain=float(gain), gain_pct=float(100 * gain / base)))
            print(f"    {arm:22s} {totals[arm].mean():>12,.0f}  "
                  f"{100 * gain / base:>7.3f}%", flush=True)
        for treatment, control, factor in (
                ("state_action_state", "state_mean", "action"),
                ("state_action_county", "exact_county_scores", "action"),
                ("exact_county_scores", "state_mean", "belief")):
            clustered = state_sign_flip_randomization(per_state[treatment], per_state[control],
                                               replicates=10000)
            bound = clustered_equivalence(per_state[treatment], per_state[control])
            draw = next(r for r in battery(totals[treatment], totals[control])
                        if r["test"] == "sign_flip")
            inference.append(dict(mobility_share=share, factor=factor,
                                  contrast=f"{treatment}_vs_{control}",
                                  difference=bound["total_difference"],
                                  draw_p=draw["p_value"],
                                  state_p=clustered["p_value"],
                                  clustered_bound=bound["bound"]))
            print(f"    {factor:7s} {treatment}_vs_{control}: "
                  f"diff {bound['total_difference']:>10,.0f}  "
                  f"state p={clustered['p_value']:.4f}", flush=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "arms_by_mobility.csv", index=False)
    tests = pd.DataFrame(inference)
    tests.to_csv(OUT / "inference_by_mobility.csv", index=False)
    print("\n" + summary.pivot(index="policy", columns="mobility_share",
                               values="gain_pct").to_string(
        float_format=lambda v: f"{v:.3f}"), flush=True)
    print("\n" + tests.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    action = tests[tests.factor == "action"]
    holds = bool((action.difference < 0).all() and (action.state_p < .05).all())
    print(f"\naction-resolution penalty keeps sign and clustered significance at every "
          f"mobility share: {holds}", flush=True)
    (OUT / "manifest.json").write_text(json.dumps(dict(
        grid=[float(v) for v in GRID], arms_at=ARMS_AT, dose=DOSE,
        joint_m_hat=point, joint_ci=[float(low), float(high)],
        interval_includes_zero=includes_zero, bootstrap_replicates=replicates,
        holdout_min_share=float(best.mobility_share),
        action_result_holds_everywhere=holds,
        note="beta refit per share; dose fixed; each share vs its own baseline",
    ), indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
