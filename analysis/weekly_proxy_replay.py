"""Re-create the calibrated weekly proxy lines and compare them with reported cases."""

from zipfile import ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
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


PROXIES = {
    "masking": ("July masking", "#077A78"),
    "covid_nonhesitancy": ("COVID vaccine non-hesitancy", "#28569C"),
    "flu_uptake": ("Medicare flu vaccine uptake", "#AD532B"),
}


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


def plot(table):
    navy = "#162F44"
    gray = "#536A80"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.labelcolor": navy,
            "xtick.color": navy,
            "ytick.color": navy,
            "text.color": navy,
        }
    )
    fig, ax = plt.subplots(figsize=(13.6, 6.7))
    fig.subplots_adjust(left=0.115, right=0.96, top=0.68, bottom=0.22)
    fig.text(
        0.055,
        0.94,
        "Reported cases and modeled infections by proxy",
        fontsize=25,
        weight="bold",
        va="top",
    )
    fig.text(
        0.055,
        0.84,
        "Fall 2020 U.S. county replay · Each proxy line uses the demographic planner",
        fontsize=13,
        va="top",
    )
    x = np.arange(len(table))
    ax.bar(
        x,
        table.nyt_reported_eligible_cases,
        width=0.68,
        color="#CCD7E1",
        label="NYT-reported cases on eligible county-days",
    )
    ax.plot(
        x,
        table.modeled_no_added_intervention_all_counties,
        color=gray,
        lw=2,
        linestyle="--",
        label="Modeled infections, no added intervention",
    )
    for index, (name, (label, color)) in enumerate(PROXIES.items()):
        ax.plot(
            x,
            table[name + "_ridge_mean_infections"],
            label=label,
            color=color,
            lw=2.1,
            marker=("o", "s", "^")[index],
            ms=4.5,
        )
    ax.set_xticks(x, [f"{d:%b} {d.day}" for d in table.week_start])
    ax.set_ylabel("Weekly count")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1e6:.1f}M"))
    ax.set_ylim(bottom=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E8EE")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#CFD9E3")
    ax.tick_params(length=0, pad=8)
    ax.legend(
        loc="lower left", bbox_to_anchor=(-0.005, 1.025), ncols=2, frameon=False, fontsize=10.5
    )
    fig.text(
        0.055,
        0.053,
        "Proxy lines show mean modeled infections over 16 paired runs at weekly dose 0.2. "
        "Reported cases cover the eligible county-days used in calibration.",
        fontsize=10,
        color=gray,
    )
    fig.savefig(OUT / "figures" / "reported-cases.png", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    table = replay_weekly()
    table.to_csv(OUT / "weekly_proxy_infections.csv", index=False, float_format="%.6f")
    plot(table)


if __name__ == "__main__":
    main()
