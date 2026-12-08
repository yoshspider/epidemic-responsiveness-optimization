"""Compare planning information and targeting on the same county epidemic."""
from pathlib import Path
import argparse
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit

from epidemic import final_study as study
from epidemic.responsiveness_mechanisms import allocate, objective, optimize

LEVELS = (.2, .4, .6, .8)


def run_grid(rates, output, iterations):
    with ZipFile(study.BUNDLE) as archive:
        n, s, i, codes, matrices, _, fitted = study.read_replay(archive.open)
        with archive.open("county_inputs.csv") as stream:
            counties = pd.read_csv(stream, dtype={"fips": str}, float_precision="round_trip")
    np.testing.assert_array_equal(counties.fips, codes)
    _, group, assign, recipients, state_n, _ = study.aggregation(codes, n, matrices)
    observed = counties.masking_response.to_numpy()
    common = counties.all_proxies_observed.to_numpy()
    proxies = ("masking", "covid_nonhesitancy", "flu_uptake")
    features = counties.drop(columns=["fips", "population", "all_proxies_observed", "EP_MINRTY",
                                      *proxies, *(key + "_response" for key in proxies)])
    county_prediction = study.predict(np.where(common, observed, np.nan), features, group)
    county_prediction = np.where(common, county_prediction, .5)
    state_prediction = (recipients @ county_prediction)[group]
    mobility = float(fitted.mobility_share.iloc[0])
    shape = (len(matrices), len(state_n))
    prevalence = (assign @ i) / state_n
    prevalence_scores = np.broadcast_to(
        np.log1p(prevalence / np.average(prevalence, weights=state_n)), shape
    )

    def score(schedule, response, gradient=False):
        return objective(schedule, n, s, i, response, matrices, beta, mobility,
                         study.MECHANISM, gradient)


    def plan_state(response, dose, warm_starts):
        uniform = np.full(shape, dose)
        best_schedule = min((uniform, *warm_starts), key=lambda plan: score(plan[:, group], response))
        best_value = score(best_schedule[:, group], response)

        def value_gradient(z):
            nonlocal best_value, best_schedule
            state_doses = allocate(z.reshape(shape), state_n, dose)
            value, gradient = score(state_doses[:, group], response, gradient=True)
            if value < best_value:
                best_value, best_schedule = value, state_doses
            state_gradient = (assign @ gradient.T).T
            tangent = state_doses * (1 - state_doses / 8)
            shift = (state_gradient * tangent).sum(axis=1) / (tangent @ state_n)
            derivative = tangent * (state_gradient - shift[:, None] * state_n)
            return value / 1e6, derivative.ravel() / 1e6

        fit = minimize(
            value_gradient,
            logit(np.clip(best_schedule / 8, 1e-7, 1 - 1e-7)).ravel(),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-18, 18)] * int(np.prod(shape)),
            options={"maxiter": iterations, "maxls": 20, "maxcor": 8, "ftol": 1e-10, "gtol": 1e-7},
        )
        return best_schedule, best_value, fit.nit, bool(fit.success)

    rows = []
    for rate in rates:
        beta = np.full(len(matrices), rate)
        for dose in LEVELS:
            initial = allocate(prevalence_scores, state_n, dose)
            pooled, pooled_loss, pooled_iters, pooled_converged = plan_state(state_prediction, dose, [initial])
            informed, informed_loss, informed_iters, informed_converged = plan_state(
                county_prediction, dose, [initial, pooled]
            )
            county, fit = optimize(
                n, s, i, county_prediction, matrices, beta, mobility, study.MECHANISM, dose,
                [initial[:, group], pooled[:, group], informed[:, group]],
                iterations=iterations, schedule="weekly",
            )
            schedules = (pooled[:, group], informed[:, group], county)
            for schedule in schedules:
                np.testing.assert_allclose(schedule @ n, dose * n.sum(), rtol=1e-8)
                assert np.isfinite(schedule).all() and schedule.min() >= 0 and schedule.max() <= 8
            assert informed_loss <= score(schedules[0], county_prediction) + .001
            assert fit["loss"] <= informed_loss + .001
            state_infections, informed_infections, county_infections = [
                score(schedule, observed) for schedule in schedules
            ]
            rows.append(dict(
                transmission=rate, dose=dose, state_plan_infections=state_infections,
                state_plan_with_county_data_infections=informed_infections,
                county_plan_infections=county_infections,
                combined_reduction_percent=100 * (1 - county_infections / state_infections),
                information_reduction_percent=100 * (1 - informed_infections / state_infections),
                targeting_reduction_percent=100 * (1 - county_infections / informed_infections),
                state_planning_iterations=pooled_iters, informed_state_planning_iterations=informed_iters,
                county_planning_iterations=fit["iterations"], state_converged=pooled_converged,
                informed_state_converged=informed_converged, county_converged=fit["converged"],
                state_planning_loss=pooled_loss, informed_state_planning_loss=informed_loss,
                county_planning_loss=fit["loss"],
            ))
            print(f"{rate:g} {dose:g}: {state_infections:,.0f} / {informed_infections:,.0f} / {county_infections:,.0f}", flush=True)


    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transmission", type=float, choices=LEVELS, nargs="+", default=LEVELS)
    parser.add_argument("--output", type=Path,
                        default=Path("results/final_study/controlled-state-vs-county.csv"))
    parser.add_argument("--iterations", type=int, default=120)
    args = parser.parse_args()
    run_grid(args.transmission, args.output, args.iterations)


if __name__ == "__main__":
    main()
