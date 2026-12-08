"""Item 3: is the action penalty an artifact of an unconverged solve?

Stage 4 found the first-order optimality condition badly violated at the
optimum: the per-capita marginal's coefficient of variation is 0.171 at the
production coupling but 0.452 at m = 0, which is the configuration Stage 2
promoted to the base case. A 60-iteration L-BFGS-B solve over 12 x 3133
variables is evidently incomplete, so every point estimate taken from it is
suspect until the direction of the bias is known.

Both arms get the same iteration budget at every level. Giving the county
planner more iterations than the state planner would manufacture exactly the
penalty under test, so the budgets are matched by construction and the state
arm is re-solved at each level too.

Prediction: the county planner has 3133 free directions per week against the
state planner's 51, so it should have more left to gain from extra iterations,
and the penalty should WIDEN. If it widens, the published penalty is a
conservative lower bound. If it narrows, the finding is partly a solver
artifact and the paper must say so.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

#: The repository root. Defaults to this script's parent directory so the
#: script runs as `python analysis/<name>.py` from anywhere; an explicit path
#: may still be passed as the first argument.
ROOT = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1])
if not (ROOT / "epidemic").is_dir():
    raise SystemExit(f"{ROOT} is not the repository root: no epidemic/ package")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from epidemic.paired_tests import clustered_equivalence, state_sign_flip_randomization  # noqa: E402
from epidemic.replay_inputs import (DRAWS, REFERENCE, TRIAL_SEED, Replay,  # noqa: E402
                                    planner, state_mean_response, uniform_draws)
from epidemic.responsiveness_mechanisms import objective  # noqa: E402
from stage3 import (CALIBRATION, DOSE, GAMMA, build_periods, refit_weekly,  # noqa: E402
                    simulate_by_state, state_action_optimize)

OUT = ROOT / "outputs/item3_convergence"
LEVELS = [60, 180, 540]
SHARES = [0.0, 0.4314]
MECHANISM = "recipient"


def kkt(schedule, grad, n):
    """CV of the per-capita marginal over interior counties, averaged over weeks.

    The budget constrains sum_i n_i d_iw, so an interior optimum requires
    dL/dd_iw = mu_w * n_i, i.e. a constant per-capita marginal.
    """
    efficiency = -grad / n
    interior = (schedule > 1e-6) & (schedule < 8 - 1e-6)
    values = []
    for week in range(schedule.shape[0]):
        pick = interior[week]
        if pick.sum() < 2:
            values.append(np.nan)
            continue
        row = efficiency[week][pick]
        values.append(row.std() / abs(row.mean()))
    return float(np.nanmean(values)), float(interior.mean())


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
    from scipy.stats import rankdata
    truth = (rankdata(july) - .5) / len(july)
    flat = np.full(len(n), REFERENCE)

    rows = []
    for share in SHARES:
        beta = refit_weekly(periods, share, n)
        replay = Replay(n=n, s=s0, i=i0, fips=fips, matrices=matrices,
                        beta=beta, mobility=share)
        belief = state_mean_response(truth, n, fips)
        uniforms = [uniform_draws(replay, seed)
                    for seed in range(TRIAL_SEED, TRIAL_SEED + DRAWS)]
        print(f"\n######## m={share}  peak R0 {beta.max() / GAMMA:.3f} ########",
              flush=True)
        for iterations in LEVELS:
            plan = planner(replay, iterations, mechanism=MECHANISM)
            schedules = {"epidemic_only": plan(flat, (), dose=DOSE),
                         "state_mean": plan(belief, (), dose=DOSE)}
            schedules["state_action_state"] = state_action_optimize(
                replay, belief, index, groups, DOSE, iterations, MECHANISM)
            for arm, schedule in schedules.items():
                np.testing.assert_allclose(schedule @ n, DOSE * n.sum(), rtol=1e-8,
                                           err_msg=f"{arm} violates the budget")
            record = dict(mobility=share, iterations=iterations)
            for arm, schedule in schedules.items():
                _, grad = objective(schedule, n, s0, i0, truth, matrices, beta,
                                    share, MECHANISM)
                cv, interior = kkt(schedule, grad, n)
                record[f"kkt_cv_{arm}"] = cv
                record[f"interior_{arm}"] = interior
            per_state, totals = {}, {}
            for arm, schedule in schedules.items():
                counts = np.asarray([simulate_by_state(schedule, truth, replay, u,
                                                       index, groups, MECHANISM)
                                     for u in uniforms])
                per_state[arm], totals[arm] = counts, counts.sum(axis=1)
            base = totals["epidemic_only"].mean()
            for arm in schedules:
                record[f"infections_{arm}"] = float(totals[arm].mean())
                record[f"gain_pct_{arm}"] = float(
                    100 * (base - totals[arm].mean()) / base)
            clustered = state_sign_flip_randomization(
                per_state["state_action_state"], per_state["state_mean"],
                replicates=10000)
            bound = clustered_equivalence(per_state["state_action_state"],
                                          per_state["state_mean"])
            record.update(action_penalty=bound["total_difference"],
                          action_state_p=clustered["p_value"],
                          action_bound=bound["bound"])
            rows.append(record)
            pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
            print(f"  iters {iterations:4d}  KKT CV county {record['kkt_cv_state_mean']:.4f} "
                  f"state {record['kkt_cv_state_action_state']:.4f}  "
                  f"county planner {record['gain_pct_state_mean']:+.3f}%  "
                  f"penalty {record['action_penalty']:>11,.0f} "
                  f"p={record['action_state_p']:.4f}", flush=True)

    frame = pd.DataFrame(rows)
    print("\n" + frame[["mobility", "iterations", "kkt_cv_state_mean",
                        "kkt_cv_state_action_state", "gain_pct_state_mean",
                        "action_penalty", "action_state_p"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    verdicts = {}
    for share in SHARES:
        pick = frame[frame.mobility == share].sort_values("iterations")
        first = float(pick.action_penalty.iloc[0])
        last = float(pick.action_penalty.iloc[-1])
        verdicts[str(share)] = dict(
            penalty_60=first, penalty_final=last, widened=bool(last < first),
            ratio=float(last / first) if first else None,
            kkt_60=float(pick.kkt_cv_state_mean.iloc[0]),
            kkt_final=float(pick.kkt_cv_state_mean.iloc[-1]))
        print(f"\nm={share}: penalty {first:,.0f} -> {last:,.0f} "
              f"({'WIDENED' if last < first else 'NARROWED'}, "
              f"ratio {last / first:.3f}); KKT CV "
              f"{pick.kkt_cv_state_mean.iloc[0]:.4f} -> "
              f"{pick.kkt_cv_state_mean.iloc[-1]:.4f}", flush=True)
    (OUT / "manifest.json").write_text(json.dumps(dict(
        levels=LEVELS, shares=SHARES, dose=DOSE, paired_draws=DRAWS,
        mechanism=MECHANISM, belief="state mean of the rank surface",
        matched_budgets=True, verdicts=verdicts,
        note="both arms re-solved at every iteration level so the comparison "
             "is not biased by unequal optimization effort",
    ), indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
