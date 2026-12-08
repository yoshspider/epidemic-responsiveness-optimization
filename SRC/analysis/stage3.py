"""Stage 3: specification robustness of the action-resolution result.

One factor at a time from a base case, plus two extreme corners. The base case
now uses mobility share 0 rather than the published 0.4314, because Stage 2
showed held-out data cannot distinguish the production share from no coupling
(p = 0.297) while the share itself earns nothing over zero. The published share
is retained as a comparability cell.

Four arms per cell. The pre-registered decision rule concerns the action
contrast, state_action_state vs state_mean, neither of which uses the
uninformed reference belief, so REFERENCE stays at 0.5 throughout for
comparability with the published tables even where the true surface has a
different mean.

The dose is held at the production value in every cell rather than re-searched,
so only the factor under test moves. Baselines therefore differ between cells
and only within-cell contrasts are comparable.

Results are appended after each cell so a partial run is still usable.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import brentq, minimize
from scipy.special import logit as logit_fn
from scipy.stats import binom, rankdata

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
                                    Replay, planner, predict, state_mean_response,
                                    svi_features, uniform_draws)
from epidemic.responsiveness_mechanisms import (RECOVERY_PROBABILITY, allocate,  # noqa: E402
                                                force, objective)

OUT = ROOT / "outputs/stage3_specification"
CALIBRATION = ROOT / "outputs/weekly_case_calibration"
WEEKS = pd.date_range("2020-09-07", periods=12, freq="7D")
DOSE = 0.10712465128295336
GAMMA = -np.expm1(-1 / 7)
BASE = dict(mobility=0.0, mechanism="recipient", transform="rank",
            ascertainment=1.0, r0_peak=None)
CELLS = [
    ("base_m0", {}),
    ("both_ends_m0", dict(mechanism="both_ends")),
    ("both_ends_m0.4314", dict(mobility=0.4314, mechanism="both_ends")),
    ("base_m0.4314", dict(mobility=0.4314)),
    ("r0_peak_2.0_m0", dict(r0_peak=2.0)),
    ("r0_peak_1.5_m0", dict(r0_peak=1.5)),
    ("ascertainment_5x_m0", dict(ascertainment=5.0)),
    ("raw_fraction_m0", dict(transform="raw")),
    ("corner_both_ends_r0_2.0_asc5_m0",
     dict(mechanism="both_ends", r0_peak=2.0, ascertainment=5.0)),
    ("logit_m0", dict(transform="logit")),
    ("ascertainment_3x_m0", dict(ascertainment=3.0)),
    ("corner_both_ends_r0_1.5_raw_asc3_m0.4314",
     dict(mobility=0.4314, mechanism="both_ends", r0_peak=1.5,
          transform="raw", ascertainment=3.0)),
]
CONTRASTS = [("action", "state_action_state", "state_mean"),
             ("belief_oracle", "exact_county_scores", "state_mean"),
             ("belief_obtainable", "county_predictor", "state_mean")]


def build_periods(counties, reports, n, matrices):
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


def refit_weekly(periods, share, n):
    rates, state = [], None
    for period in periods:
        s0, i0, matrix, observed = period
        valid = np.isfinite(observed).all(axis=0)
        target = observed[:, valid].sum()

        def replay(rate):
            s, i = (state[0].copy(), state[1].copy()) if state else (
                s0.copy().astype(float), i0.copy().astype(float))
            daily = []
            for _ in range(7):
                prevalence = i / n
                hazard = rate * (1 - share) * prevalence + rate * share * (matrix @ prevalence)
                new = s * -np.expm1(-hazard)
                i += new - i * RECOVERY_PROBABILITY
                s -= new
                daily.append(new)
            return np.asarray(daily), (s, i)

        rate = brentq(lambda rate: replay(rate)[0][:, valid].sum() - target, 0, 1.5)
        _, state = replay(rate)
        rates.append(rate)
    return np.asarray(rates)


def state_action_optimize(replay, response, index, groups, dose, iterations, mechanism):
    n_state = np.bincount(index, weights=replay.n, minlength=groups)
    shape = (replay.weeks, groups)
    best = [np.inf, None]

    def value_gradient(z):
        state_dose = allocate(z.reshape(shape), n_state, dose)
        county_dose = state_dose[:, index]
        value, grad = objective(county_dose, replay.n, replay.s, replay.i, response,
                                replay.matrices, replay.beta, replay.mobility, mechanism)
        if value < best[0]:
            best[:] = [value, county_dose.copy()]
        aggregated = np.stack([np.bincount(index, weights=grad[week], minlength=groups)
                               for week in range(replay.weeks)])
        tangent = state_dose * (1 - state_dose / 8)
        derivative = tangent * (aggregated - n_state[None, :] *
                                (aggregated * tangent).sum(axis=1)[:, None] /
                                (n_state[None, :] * tangent).sum(axis=1)[:, None])
        return value / 1e6, derivative.ravel() / 1e6

    start = logit_fn(np.clip(np.full(shape, dose) / 8, 1e-7, 1 - 1e-7)).ravel()
    minimize(value_gradient, start, jac=True, method="L-BFGS-B",
             bounds=[(-18, 18)] * int(np.prod(shape)),
             options={"maxiter": iterations, "maxls": 20, "maxcor": 8,
                      "ftol": 1e-10, "gtol": 1e-7})
    if best[1] is None:
        raise ValueError("state-action optimization produced no feasible schedule")
    return best[1]


def simulate_by_state(schedule, truth, replay, uniforms, index, groups, mechanism):
    s, i = replay.s.astype(np.int64), replay.i.astype(np.int64)
    initial = s.copy()
    weekly_beta = np.broadcast_to(np.asarray(replay.beta, dtype=float), (replay.weeks,))
    for day, (u_new, u_recovered) in enumerate(uniforms):
        week = day // 7
        h = force(i, replay.n, truth, schedule[week], replay.matrices[week],
                  weekly_beta[week], replay.mobility, mechanism)
        new = binom.ppf(u_new, s, -np.expm1(-h)).astype(np.int64)
        recovered = binom.ppf(u_recovered, i, RECOVERY_PROBABILITY).astype(np.int64)
        s -= new
        i += new - recovered
    return np.bincount(index, weights=(initial - s).astype(float), minlength=groups)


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
    periods = build_periods(counties, reports, n, matrices)
    with np.load(CALIBRATION / "initial_replay.npz") as initial:
        if not np.array_equal(initial["fips"], fips):
            raise ValueError("county order differs from the stored replay")
        s0, i0 = initial["s"].astype(float), initial["i"].astype(float)
    index, labels = pd.factorize(np.asarray([code[:2] for code in fips]))
    groups = len(labels)

    mask = pd.read_csv(ROOT / "data/raw/nyt_mask_use.csv",
                       dtype={"COUNTYFP": str}).set_index("COUNTYFP")
    july = (mask.ALWAYS + mask.FREQUENTLY + .5 * mask.SOMETIMES).reindex(fips).to_numpy()
    clipped = np.clip(july, 1e-4, 1 - 1e-4)
    raw_logit = np.log(clipped / (1 - clipped))
    surfaces = {
        "rank": (rankdata(july) - .5) / len(july),
        "raw": july,
        # Min-max rescaled: a raw logit is negative for low-masking counties,
        # which would make the intervention increase their hazard.
        "logit": (raw_logit - raw_logit.min()) / (raw_logit.max() - raw_logit.min()),
    }
    features = svi_features(fips, n, ROOT / "data/raw")
    states = [code[:2] for code in fips]
    betas = {share: refit_weekly(periods, share, n) for share in (0.0, 0.4314)}
    for share, beta in betas.items():
        print(f"refit m={share}: beta {beta.min():.4f}-{beta.max():.4f}, "
              f"peak R0 {beta.max() / GAMMA:.3f}", flush=True)

    summary_path, tests_path = OUT / "summary.csv", OUT / "inference.csv"
    summaries, inference = [], []
    for name, override in CELLS:
        cell = {**BASE, **override}
        beta = betas[cell["mobility"]].copy()
        if cell["r0_peak"] is not None:
            beta = beta * (cell["r0_peak"] * GAMMA / beta.max())
        k = cell["ascertainment"]
        s, i = (n - np.clip(k * (n - s0), 0, n), np.clip(k * i0, 0, n)) if k != 1 else (s0, i0)
        s = np.maximum(s, 0.)
        truth = surfaces[cell["transform"]]
        replay = Replay(n=n, s=s, i=i, fips=fips, matrices=matrices,
                        beta=beta, mobility=cell["mobility"])
        print(f"\n=== {name} === mechanism={cell['mechanism']} transform="
              f"{cell['transform']} asc={k}x m={cell['mobility']} "
              f"peakR0={beta.max() / GAMMA:.3f}", flush=True)
        plan = planner(replay, ITERATIONS, mechanism=cell["mechanism"])
        # The predictor is refit per cell because the target surface changes
        # with the transform; it is the obtainable belief, the oracle is not.
        beliefs = {"epidemic_only": np.full(len(n), REFERENCE),
                   "state_mean": state_mean_response(truth, n, fips),
                   "county_predictor": predict(truth, features, states),
                   "exact_county_scores": truth}
        schedules = {}
        for arm, belief in beliefs.items():
            schedules[arm] = plan(belief, (), dose=DOSE)
        schedules["state_action_state"] = state_action_optimize(
            replay, beliefs["state_mean"], index, groups, DOSE, ITERATIONS,
            cell["mechanism"])
        for arm, schedule in schedules.items():
            np.testing.assert_allclose(schedule @ n, DOSE * n.sum(), rtol=1e-8,
                                       err_msg=f"{name}/{arm} violates the budget")
        uniforms = [uniform_draws(replay, seed)
                    for seed in range(TRIAL_SEED, TRIAL_SEED + DRAWS)]
        per_state, totals = {}, {}
        for arm, schedule in schedules.items():
            counts = np.asarray([simulate_by_state(schedule, truth, replay, u, index,
                                                   groups, cell["mechanism"])
                                 for u in uniforms])
            per_state[arm], totals[arm] = counts, counts.sum(axis=1)
        base = totals["epidemic_only"].mean()
        for arm in schedules:
            gain = base - totals[arm].mean()
            summaries.append(dict(cell=name, **cell, policy=arm,
                                  mean_infections=float(totals[arm].mean()),
                                  gain=float(gain), gain_pct=float(100 * gain / base)))
            print(f"  {arm:22s} {totals[arm].mean():>12,.0f}  {100 * gain / base:>7.3f}%",
                  flush=True)
        for factor, treatment, control in CONTRASTS:
            clustered = state_sign_flip_randomization(per_state[treatment], per_state[control],
                                               replicates=10000)
            bound = clustered_equivalence(per_state[treatment], per_state[control])
            draw = next(r for r in battery(totals[treatment], totals[control])
                        if r["test"] == "sign_flip")
            inference.append(dict(cell=name, **cell, factor=factor,
                                  contrast=f"{treatment}_vs_{control}",
                                  difference=bound["total_difference"],
                                  draw_p=draw["p_value"], state_p=clustered["p_value"],
                                  clustered_bound=bound["bound"]))
            print(f"  {factor:7s} diff {bound['total_difference']:>11,.0f}  "
                  f"state p={clustered['p_value']:.4f}  "
                  f"bound {bound['bound']:>10,.0f}", flush=True)
        pd.DataFrame(summaries).to_csv(summary_path, index=False)
        pd.DataFrame(inference).to_csv(tests_path, index=False)

    tests = pd.DataFrame(inference)
    action = tests[tests.factor == "action"]
    holds = bool((action.difference < 0).all() and (action.state_p < .05).all())
    ratio = []
    for cell in action.cell.unique():
        a = float(action.loc[action.cell == cell, "difference"].iloc[0])
        oracle = float(tests.loc[(tests.cell == cell)
                                 & (tests.factor == "belief_oracle"),
                                 "difference"].iloc[0])
        obtainable = float(tests.loc[(tests.cell == cell)
                                     & (tests.factor == "belief_obtainable"),
                                     "difference"].iloc[0])
        ratio.append(dict(cell=cell, action=a, belief_oracle=oracle,
                          belief_obtainable=obtainable,
                          action_over_oracle=abs(a / oracle) if oracle else np.nan,
                          action_over_obtainable=(abs(a / obtainable) if obtainable
                                                  else np.nan)))
    ratios = pd.DataFrame(ratio)
    ratios.to_csv(OUT / "action_belief_ratio.csv", index=False)
    print("\n" + action[["cell", "difference", "state_p", "clustered_bound"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    print("\n" + ratios.to_string(index=False, float_format=lambda v: f"{v:.2f}"), flush=True)
    print(f"\naction penalty keeps sign and clustered significance in every cell: {holds}",
          flush=True)
    print("", flush=True)
    print("ratios are descriptive; the binding criterion is sign and clustered "
          "significance.", flush=True)
    print("Amendment 2: the original 10:1 rule conflated the oracle and "
          "obtainable increments.", flush=True)
    (OUT / "manifest.json").write_text(json.dumps(dict(
        cells=[name for name, _ in CELLS], base=BASE, dose=DOSE,
        iterations=ITERATIONS, paired_draws=DRAWS, starts="cold",
        action_holds_everywhere=holds,
        ratio_action_over_oracle=[float(v) for v in ratios.action_over_oracle],
        ratio_action_over_obtainable=[float(v) for v in ratios.action_over_obtainable],
        note="dose fixed across cells; beta refit per mobility share then rescaled "
             "for regime; logit surface min-max rescaled to stay non-negative",
    ), indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
