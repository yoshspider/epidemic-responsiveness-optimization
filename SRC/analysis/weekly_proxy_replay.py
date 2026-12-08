"""Re-create the calibrated weekly proxy counts and compare them with reported cases."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from epidemic.final_study import (
    BUNDLE,
    MECHANISM,
    OUT,
    aggregation,
    case_counts,
    paired_trials,
    predict,
    read_replay,
)
from epidemic.responsiveness_mechanisms import optimize


PROXIES = ("masking", "covid_nonhesitancy", "flu_uptake")


def replay_weekly():
    with ZipFile(BUNDLE) as archive:
        n, s, i, codes, matrices, _, fitted = read_replay(archive.open)
        with archive.open("county_inputs.csv") as handle:
            county = pd.read_csv(handle, dtype={"fips": str}, float_precision="round_trip")
    np.testing.assert_array_equal(county.fips, codes)

    _, group, *_ = aggregation(codes, n, matrices)
    common = county.all_proxies_observed.to_numpy()
    features = county.drop(
        columns=[
            "fips",
            "population",
            "all_proxies_observed",
            "EP_MINRTY",
            *PROXIES,
            *(name + "_response" for name in PROXIES),
        ]
    )
    beta = fitted.beta.to_numpy()
    mobility = float(fitted.mobility_share.iloc[0])
    dose = 0.2

    def plan(response, starts=()):
        return optimize(
            n,
            s,
            i,
            response,
            matrices,
            beta,
            mobility,
            MECHANISM,
            dose,
            starts,
            iterations=60,
            schedule="weekly",
        )[0]

    baseline = plan(np.full(len(n), 0.5))
    seeds = list(range(1049200, 1049216))
    uniforms = np.stack(
        [np.random.default_rng(seed).random((84, 2, len(n))) for seed in seeds], axis=1
    )
    np.maximum(uniforms, np.finfo(float).tiny, out=uniforms)
    published = pd.read_csv(OUT / "allocation_trials.csv").query(
        "budget == 0.2 and beta == 'calibrated' and planner == 'ridge'"
    )
    table = case_counts(fitted)
    for name in PROXIES:
        truth = county[name + "_response"].to_numpy()
        predicted = predict(np.where(common, truth, np.nan), features, group)
        schedule = plan(np.where(common, predicted, 0.5), [baseline])
        weekly_counts = np.zeros((len(matrices), 1, len(seeds)), dtype=np.int64)
        totals = paired_trials(
            {"ridge": schedule},
            truth,
            n,
            s,
            i,
            matrices,
            beta,
            mobility,
            uniforms,
            weekly_counts=weekly_counts,
        )["ridge"]
        expected = (
            published.loc[published.proxy.eq(name)].set_index("seed").loc[seeds, "infections"]
        )
        np.testing.assert_array_equal(totals, expected)
        np.testing.assert_array_equal(totals, weekly_counts.sum(axis=0)[0])
        table[name + "_ridge_mean_infections"] = weekly_counts[:, 0, :].mean(axis=1)
        print(f"{name}: matched all {len(seeds)} published totals", flush=True)
    return table


def main():
    table = replay_weekly()
    table.to_csv(OUT / "weekly_proxy_infections.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
