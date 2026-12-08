"""Run the three-proxy study on the calibrated fall 2020 county replay."""

import argparse
import json
from importlib.metadata import version
from itertools import product
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import binom, binomtest, rankdata

from .data import RAW, WEEKS, fips
from .responsiveness_mechanisms import RECOVERY_PROBABILITY, force, optimize
from .us_case_calibrated_proxy import CALIBRATION, predict, simulate

OUT = Path("results/final_study")
MECHANISM = "recipient"
BUNDLE = Path("data/replay-inputs.zip")
LEVELS = (0.2, 0.4, 0.6, 0.8)
SCENARIOS = [(0.2, "calibrated"), *product(LEVELS, map(str, LEVELS))]
FEATURES = [
    "E_PCI",
    "EP_POV",
    "EP_UNEMP",
    "EP_NOHSDP",
    "EP_AGE65",
    "EP_DISABL",
    "EP_SNGPNT",
    "EP_LIMENG",
    "EP_NOVEH",
    "EP_UNINSUR",
    "AREA_SQMI",
]
MATCH_FEATURES = [
    "EP_POV",
    "EP_AGE65",
    "EP_MINRTY",
    "EP_UNEMP",
    "EP_NOHSDP",
    "log_population",
    "log_density",
]


def indexed(frame, column):
    result = frame.set_index(column)
    if not result.index.is_unique:
        raise ValueError(f"Duplicate county keys in {column}")
    return result


def county_table(codes, n):
    mask = pd.read_csv(RAW / "nyt_mask_use.csv", dtype={"COUNTYFP": str})
    mask["COUNTYFP"] = fips(mask.COUNTYFP)
    mask = indexed(mask, "COUNTYFP")
    categories = mask[["NEVER", "RARELY", "SOMETIMES", "FREQUENTLY", "ALWAYS"]]
    if not np.allclose(categories.sum(axis=1), 1, atol=0.003):
        raise ValueError("Unexpected NYT masking proportions")
    july = mask.ALWAYS + mask.FREQUENTLY + 0.5 * mask.SOMETIMES

    hhs = pd.read_csv(
        RAW / "hhs_hesitancy.csv",
        dtype=str,
        usecols=lambda name: name.lower().replace(" ", "_") in {"fips_code", "estimated_hesitant"},
    )
    hhs.columns = hhs.columns.str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True).str.strip("_")
    hhs["fips_code"] = fips(hhs.fips_code)
    hesitancy = pd.to_numeric(indexed(hhs, "fips_code").estimated_hesitant)

    flu = pd.read_csv(
        RAW / "chr_2020.csv",
        skiprows=1,
        encoding="latin-1",
        usecols=["fipscode", "v155_rawvalue"],
        dtype={"fipscode": str},
    )
    flu = flu.loc[flu.fipscode.notna() & ~flu.fipscode.str.endswith("000", na=False)].copy()
    flu["fipscode"] = fips(flu.fipscode)
    uptake = pd.to_numeric(indexed(flu, "fipscode").v155_rawvalue)
    proxies = pd.DataFrame(
        {"masking": july, "covid_nonhesitancy": 1 - hesitancy, "flu_uptake": uptake}
    ).reindex(codes)
    if ((proxies < 0) | (proxies > 1)).any().any():
        raise ValueError("A proxy falls outside the expected fraction range")
    covered = proxies.notna().all(axis=1)
    if covered.mean() < 0.9 or n[covered].sum() / n.sum() < 0.95:
        raise ValueError("The common proxy cohort has unexpectedly low coverage")

    svi = pd.read_csv(RAW / "alternative_sources/cdc_svi2018_counties.csv", dtype={"FIPS": str})
    svi["FIPS"] = fips(svi.FIPS)
    features = indexed(svi, "FIPS")[FEATURES + ["EP_MINRTY"]].reindex(codes)
    features = features.apply(pd.to_numeric, errors="raise").where(lambda x: x >= 0)
    features["log_population"] = np.log(n)
    features["log_density"] = np.log1p(n / features.pop("AREA_SQMI").replace(0, np.nan))
    return proxies, features, covered.to_numpy()


def sign_summary(difference):
    """Exact two-sided paired sign test, omitting exact ties."""
    difference = np.asarray(difference)
    wins = int(np.sum(difference > 0))
    losses = int(np.sum(difference < 0))
    return dict(
        n_pairs=len(difference),
        wins=wins,
        losses=losses,
        p=binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
    )


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(order))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def aggregation(codes, n, matrices):
    states, group = np.unique([code[:2] for code in codes], return_inverse=True)
    assign = sparse.csr_matrix(
        (np.ones(len(n)), (group, np.arange(len(n)))), shape=(len(states), len(n))
    )
    state_n = assign @ n
    recipients = sparse.diags(1 / state_n) @ assign @ sparse.diags(n)
    # Preserve within-state mobility on the diagonal and zero-flow counties in the weights.
    state_matrices = [(recipients @ matrix @ assign.T).tocsr() for matrix in matrices]
    np.testing.assert_allclose(assign @ n, state_n)
    for county, pooled in zip(matrices, state_matrices, strict=True):
        np.testing.assert_allclose(
            pooled @ np.ones(len(states)), recipients @ (county @ np.ones(len(n))), atol=1e-12
        )
    return states, group, assign, recipients, state_n, state_matrices


def resolution_check(codes, n, matrices, pooled, reports, fit):
    """Compare four prefitted, one-week forecasts on identical case reporting support."""
    states, _, assign, _, state_n, state_matrices = pooled
    counts = reports.pivot(index="date", columns="fips", values="cases").sort_index()
    counts = counts.reindex(columns=codes).ffill().fillna(0)
    usable = reports.reported_incidence.ge(0) & ~reports.date_gap
    observed = reports.assign(target=reports.reported_incidence.where(usable))
    observed = observed.pivot(index="date", columns="fips", values="target")
    fit = fit.set_index("model").loc["continuous_fit"]
    beta, mobility = fit.beta_total, fit.m
    errors = []
    for week, start in enumerate(WEEKS[8:], start=8):
        recent = counts.loc[start - pd.Timedelta(days=1)].to_numpy()
        removed = counts.loc[start - pd.Timedelta(days=8)].to_numpy()
        valid = (recent >= removed) & (recent <= n) & (removed >= 0)
        cumulative = np.clip(recent, 0, n)
        cs = n - cumulative
        ci = cumulative - np.clip(removed, 0, cumulative)
        ss, si = assign @ cs, assign @ ci
        window = observed.reindex(index=pd.date_range(start, periods=7), columns=codes).to_numpy(
            copy=True
        )
        window[:, ~valid] = np.nan
        for day, cases in enumerate(window):
            county_new = cs * -np.expm1(
                -force(ci, n, 0, 0, matrices[week], beta, mobility, MECHANISM)
            )
            state_new = ss * -np.expm1(
                -force(si, state_n, 0, 0, state_matrices[week], beta, mobility, MECHANISM)
            )
            keep = np.isfinite(cases)
            population = assign @ np.where(keep, n, 0)
            target = assign @ np.nan_to_num(cases)
            county = assign @ np.where(keep, county_new, 0)
            # State model is well mixed, so its expected cases are proportional to resident count.
            statewide = state_new * population / state_n
            cs -= county_new
            ci += county_new - RECOVERY_PROBABILITY * ci
            ss -= state_new
            si += state_new - RECOVERY_PROBABILITY * si
            for j in np.flatnonzero(population >= 0.95 * state_n):
                scale = 100_000 / population[j]
                errors.append(
                    (
                        states[j],
                        week,
                        day,
                        population[j] / state_n[j],
                        scale * abs(target[j] - county[j]),
                        scale * abs(target[j] - statewide[j]),
                    )
                )
    daily = pd.DataFrame(
        errors,
        columns=["state_fips", "week", "day", "population_coverage", "county_error", "state_error"],
    )
    # Keep the same full outcome window for every state in the paired test.
    full_window = daily.groupby("state_fips").week.transform("size").eq(28)
    summaries = daily[full_window].groupby("state_fips")[["county_error", "state_error"]].mean()
    delta = summaries.state_error - summaries.county_error
    summaries.to_csv(OUT / "state_errors.csv")
    return dict(
        mean_county_mae=summaries.county_error.mean(),
        mean_state_mae=summaries.state_error.mean(),
        median_state_minus_county_mae=delta.median(),
        **sign_summary(delta),
    )


def border_check(proxies, features, common, adjacency):
    adjacency["fips"] = adjacency.fips.ffill()
    pairs = adjacency[["fips", "neighbor_fips"]].dropna()
    features = features[MATCH_FEATURES].copy()
    comparable = features.notna().all(axis=1) & common
    values = features.loc[comparable]
    z = (values - values.mean()) / values.std(ddof=0)
    profiles = dict(zip(z.index, z.to_numpy()))
    neighbors = {code: set() for code in z.index}
    for a, b in pairs.itertuples(index=False, name=None):
        if a != b and a in neighbors and b in neighbors:
            neighbors[a].add(b)
            neighbors[b].add(a)

    def distance(a, b):
        return float(np.sqrt(np.mean((profiles[a] - profiles[b]) ** 2)))

    candidates = []
    for a, adjacent in neighbors.items():
        controls = [(distance(a, c), c) for c in adjacent if c[:2] == a[:2]]
        for b in adjacent:
            if a[:2] == b[:2]:
                continue
            cross = distance(a, b)
            if cross > 0.75:
                continue
            matched = [
                (abs(within - cross), within, c)
                for within, c in controls
                if within <= 0.75 and abs(within - cross) <= 0.15
            ]
            if matched:
                _, within, c = min(matched)
                border = "-".join(sorted([a[:2], b[:2]]))
                candidates.append((border, a, b, c, cross, within))
    triples = pd.DataFrame(
        candidates,
        columns=["border", "anchor", "cross", "control", "cross_distance", "within_distance"],
    )
    if triples.empty:
        raise ValueError("No cross-border matches met the demographic calipers")
    triples = triples.sort_values(["cross_distance", "within_distance", "anchor", "cross"])
    # Select state-disjoint border groups using match counts only, prior to examining outcomes.
    selected, used_states = [], set()
    for border, _ in sorted(
        triples.groupby("border").size().items(), key=lambda row: (-row[1], row[0])
    ):
        state_pair = set(border.split("-"))
        if not used_states & state_pair:
            selected.append(border)
            used_states.update(state_pair)
    keep, used_counties = [], set()
    for row in triples.itertuples():
        participants = {row.anchor, row.cross, row.control}
        if row.border in selected and not used_counties & participants:
            keep.append(row.Index)
            used_counties.update(participants)
    triples = triples.loc[keep].copy()
    border_results = []
    for name, raw in proxies.items():
        anchor = raw.loc[triples.anchor].to_numpy()
        cross = 100 * np.abs(anchor - raw.loc[triples.cross].to_numpy())
        within = 100 * np.abs(anchor - raw.loc[triples.control].to_numpy())
        triples[name + "_cross_gap_pp"] = cross
        triples[name + "_within_gap_pp"] = within
        delta = pd.Series(cross - within, index=triples.index).groupby(triples.border).mean()
        border_results.append(
            dict(
                proxy=name,
                matched_triples=len(triples),
                median_cross_gap_pp=np.median(cross),
                median_within_gap_pp=np.median(within),
                median_border_excess_pp=delta.median(),
                **sign_summary(delta),
            )
        )
    triples.to_csv(OUT / "border_matches.csv", index=False)
    result = pd.DataFrame(border_results)
    result["p_holm"] = holm(result.p.to_numpy())
    result.to_csv(OUT / "border_tests.csv", index=False)


def paired_trials(
    plans, truth, n, s0, i0, matrices, beta, mobility, uniforms, *, weekly_counts=None
):
    """Common inverse-CDF binomial draws across same-seed alternatives."""
    names = list(plans)
    draws = uniforms.shape[1]
    shape = (len(n), len(names), draws)
    s = np.broadcast_to(s0[:, None, None], shape).copy().astype(np.int64)
    i = np.broadcast_to(i0[:, None, None], shape).copy().astype(np.int64)
    dose = np.stack(list(plans.values()), axis=2)
    protection = np.exp(-truth[None, :, None] * dose)[..., None]
    for day in range(len(uniforms)):
        week = day // 7
        prevalence = i / n[:, None, None]
        travel = (matrices[week] @ prevalence.reshape(len(n), -1)).reshape(shape)
        hazard = beta[week] * protection[week] * ((1 - mobility) * prevalence + mobility * travel)
        if not np.any(i):
            break
        new = binom.ppf(uniforms[day, :, 0].T[:, None, :], s, -np.expm1(-hazard)).astype(np.int64)
        recovered = binom.ppf(uniforms[day, :, 1].T[:, None, :], i, RECOVERY_PROBABILITY).astype(
            np.int64
        )
        if weekly_counts is not None:
            weekly_counts[week] += new.sum(axis=0)
        s -= new
        i += new - recovered
    if np.any(s < 0) or np.any(i < 0):
        raise ValueError("Impossible SIR compartment counts")
    return dict(zip(names, s0.sum() - s.sum(axis=0)))


def allocation_check(
    targets, features, common, n, s, i, matrices, pooled, fitted, iterations, draws, scenarios=None
):
    _, group, assign, recipients, state_n, state_matrices = pooled
    share = float(fitted.mobility_share.iloc[0])
    reference = np.full(len(n), 0.5)
    years = {
        name: "retrospective 2021" if name == "covid_nonhesitancy" else "pre-replay"
        for name in targets
    }
    predictions, accuracy = {}, []
    for name, truth in targets.items():
        heldout = predict(np.where(common, truth, np.nan), features, group)
        predictions[name] = np.where(common, heldout, 0.5)
        errors = pd.DataFrame(
            dict(
                state=group[common],
                baseline=np.abs(truth[common] - 0.5),
                ridge=np.abs(truth[common] - heldout[common]),
            )
        )
        by_state = errors.groupby("state").mean()
        accuracy.append(
            dict(
                proxy=name,
                timing=years[name],
                baseline_mae=errors.baseline.mean(),
                ridge_mae=errors.ridge.mean(),
                **sign_summary(by_state.baseline - by_state.ridge),
            )
        )
    accuracy = pd.DataFrame(accuracy)
    accuracy["p_holm"] = holm(accuracy.p.to_numpy())
    accuracy.to_csv(OUT / "prediction_tests.csv", index=False)
    trial_rows = []
    seeds = list(range(1049200, 1049200 + draws))
    uniforms = np.stack(
        [np.random.default_rng(seed).random((84, 2, len(n))) for seed in seeds], axis=1
    )
    np.maximum(uniforms, np.finfo(float).tiny, out=uniforms)

    if scenarios is None:
        scenarios = SCENARIOS
    for budget, rate in scenarios:
        beta = fitted.beta.to_numpy() if rate == "calibrated" else np.full(12, float(rate))

        def plan(response, starts=()):
            return optimize(
                n,
                s,
                i,
                response,
                matrices,
                beta,
                share,
                MECHANISM,
                budget,
                starts,
                iterations,
                schedule="weekly",
            )[0]

        def state_plan(response):
            result, _ = optimize(
                state_n,
                assign @ s,
                assign @ i,
                recipients @ response,
                state_matrices,
                beta,
                share,
                MECHANISM,
                budget,
                iterations=iterations,
                schedule="weekly",
            )
            return result[:, group]

        # Saturated epidemics can trap the fine-scale solver near a flat objective.
        # The state-derived starts are feasible county schedules at the same budget.
        stress = rate in {"0.6", "0.8"}
        baseline = plan(reference, [state_plan(reference)] if stress else ())
        for name, truth in targets.items():
            statewide = state_plan(predictions[name]) if stress or name == "masking" else None
            predictor_starts = [baseline, statewide] if stress else [baseline]
            predictor = plan(predictions[name], predictor_starts)
            exact_starts = (
                [baseline, predictor, state_plan(truth)] if stress else [baseline, predictor]
            )
            exact = plan(truth, exact_starts)
            plans = {"epidemic_only": baseline, "ridge": predictor, "exact": exact}
            if name == "masking":
                plans["state_ridge"] = statewide
            for schedule in plans.values():
                np.testing.assert_allclose(schedule @ n, budget * n.sum(), rtol=1e-8)
            values = paired_trials(plans, truth, n, s, i, matrices, beta, share, uniforms)
            for label, totals in values.items():
                trial_rows.extend(
                    dict(
                        budget=budget,
                        beta=rate,
                        proxy=name,
                        planner=label,
                        seed=seed,
                        infections=int(total),
                    )
                    for seed, total in zip(seeds, totals, strict=True)
                )
            print(f"Completed {name}, dose {budget}, beta {rate}", flush=True)
        trials = pd.DataFrame(trial_rows)
        trials.to_csv(OUT / "allocation_trials.csv", index=False)
        summarize_infections(trials).to_csv(OUT / "infection_totals.csv", index=False)
        summarize_allocations(trials).to_csv(OUT / "allocation_tests.csv", index=False)


def summarize_infections(trials):
    """Absolute simulated infection totals for each planner and scenario."""
    keys = ["budget", "beta", "proxy", "planner"]
    return (
        trials.groupby(keys, sort=False)
        .infections.agg(
            draws="size",
            mean_infections="mean",
            sd_infections="std",
            minimum_infections="min",
            maximum_infections="max",
        )
        .reset_index()
    )


def case_counts(weekly_fit):
    """Expose historical observations and calibrated no-added-intervention totals."""
    columns = {
        "week": "week_start",
        "observed": "nyt_reported_eligible_cases",
        "fitted": "modeled_no_added_intervention_on_eligible_county_days",
        "modeled_all_counties": "modeled_no_added_intervention_all_counties",
    }
    return (
        weekly_fit.loc[:, list(columns)]
        .rename(columns=columns)
        .astype({"nyt_reported_eligible_cases": int})
    )


def summarize_allocations(trials):
    comparisons = []
    for (budget, rate, proxy), frame in trials.groupby(["budget", "beta", "proxy"], sort=False):
        values = frame.pivot(index="seed", columns="planner", values="infections")
        contrasts = [("epidemic_only", "ridge"), ("epidemic_only", "exact"), ("ridge", "exact")]
        if "state_ridge" in values:
            contrasts.append(("state_ridge", "ridge"))
        for comparator, planner in contrasts:
            first, second = values[comparator], values[planner]
            if first.isna().any() or second.isna().any():
                raise ValueError("An allocation contrast is missing paired draws")
            delta = first - second
            comparisons.append(
                dict(
                    budget=budget,
                    beta=rate,
                    proxy=proxy,
                    planner=planner,
                    comparator=comparator,
                    comparator_mean=first.mean(),
                    planner_mean=second.mean(),
                    mean_fewer_infections=delta.mean(),
                    fewer_pct=100 * delta.mean() / first.mean(),
                    **sign_summary(delta),
                )
            )
    summary = pd.DataFrame(comparisons)
    summary["p_holm"] = holm(summary.p.to_numpy())
    return summary


def simulator_parity():
    """Verify the vectorized paired draw path against the original replay simulator."""
    n = np.array([2500, 1200, 800])
    s, i = np.array([2000, 1000, 750]), np.array([300, 100, 25])
    m = sparse.csr_matrix([[0, 0.6, 0.4], [0.6, 0, 0.4], [0.4, 0.6, 0]])
    matrices = [m, m]
    beta, share, truth = np.array([0.2, 0.8]), 0.43, np.array([0.2, 0.5, 0.8])
    plans = {"zero": np.zeros((2, 3)), "dose": np.array([[0.8, 0.4, 0.2], [0.0, 0.1, 0.8]])}
    uniforms = np.random.default_rng(42).random((14, 3, 2, 3))
    result = paired_trials(plans, truth, n, s, i, matrices, beta, share, uniforms)
    for name, plan in plans.items():
        expected = [
            simulate(plan, truth, n, s, i, matrices, beta, share, uniforms[:, j]) for j in range(3)
        ]
        np.testing.assert_array_equal(result[name], expected)
    zeros = paired_trials(plans, truth, n, s, i, matrices, np.zeros(2), share, uniforms)
    np.testing.assert_array_equal(list(zeros.values()), 0)


def read_replay(open_input):
    with open_input("initial_replay.npz") as handle, np.load(handle) as initial:
        n, s, i, codes = (initial[key] for key in ("n", "s", "i", "fips"))
    matrices = []
    for week in range(12):
        with open_input(f"mobility_{week}.npz") as handle:
            matrices.append(sparse.load_npz(handle))
    with open_input("continuous_summary.csv") as handle:
        continuous_fit = pd.read_csv(handle)
    with open_input("weekly_tracking_fit.csv") as handle:
        weekly_fit = pd.read_csv(handle, parse_dates=["week"])
    if not np.array_equal(weekly_fit.week.to_numpy(), WEEKS.to_numpy()):
        raise ValueError("Calibrated rates do not align with the 12 mobility weeks")
    return n, s, i, codes, matrices, continuous_fit, weekly_fit


def read_auxiliary(open_input):
    with open_input("nyt_daily_reports.csv") as handle:
        reports = pd.read_csv(
            handle,
            dtype={"fips": str},
            parse_dates=["date"],
            usecols=["fips", "date", "cases", "date_gap", "reported_incidence"],
        )
    with open_input("county_adjacency2010.txt") as handle:
        adjacency = pd.read_csv(
            handle,
            sep="\t",
            header=None,
            names=["county", "fips", "neighbor", "neighbor_fips"],
            dtype=str,
            encoding="latin-1",
        )
    return reports, adjacency


def pack_inputs(aligned, reports):
    fields = ["fips", "date", "cases", "reported_incidence", "date_gap"]
    # Holdout initialization needs eight days of cumulative reports before Nov 2.
    start = WEEKS[8] - pd.Timedelta(days=8)
    end = WEEKS[-1] + pd.Timedelta(days=6)
    reports = reports.loc[
        reports.date.between(start, end) & reports.fips.isin(aligned.index), fields
    ]
    temp = BUNDLE.with_suffix(".part")
    with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("county_inputs.csv", aligned.to_csv(index_label="fips"))
        archive.writestr("nyt_daily_reports.csv", reports.to_csv(index=False))
        archive.write(RAW / "county_adjacency2010.txt", "county_adjacency2010.txt")
        names = ["initial_replay.npz", "continuous_summary.csv", "weekly_tracking_fit.csv"]
        names += [f"mobility_{week}.npz" for week in range(12)]
        for name in names:
            archive.write(CALIBRATION / name, name)
        metadata = ["bootstrap_downloads.json", "study_downloads.json"]
        metadata += [f"midterm_mobility/{week:%Y_%m_%d}.json" for week in WEEKS]
        provenance = [
            json.loads((RAW / name).read_text()) for name in metadata if (RAW / name).exists()
        ]
        archive.writestr("source_provenance.json", json.dumps(provenance, indent=2))
    temp.replace(BUNDLE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument(
        "--from-raw", action="store_true", help="Rebuild aligned inputs from the original sources"
    )
    parser.add_argument(
        "--pack-inputs", action="store_true", help="Package the prepared inputs for offline runs"
    )
    args = parser.parse_args()
    if args.iterations < 1 or args.draws < 1:
        parser.error("iterations and draws must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    simulator_parity()
    raw = args.from_raw or args.pack_inputs or not BUNDLE.exists()
    if raw:
        replay = read_replay(lambda name: (CALIBRATION / name).open("rb"))
        paths = {
            "nyt_daily_reports.csv": Path("data/transformed/nyt_daily_reports.csv"),
            "county_adjacency2010.txt": RAW / "county_adjacency2010.txt",
        }
        reports, adjacency = read_auxiliary(lambda name: paths[name].open("rb"))
    else:
        with ZipFile(BUNDLE) as archive:
            replay = read_replay(archive.open)
            reports, adjacency = read_auxiliary(archive.open)
            with archive.open("county_inputs.csv") as handle:
                aligned = pd.read_csv(handle, dtype={"fips": str}, float_precision="round_trip")
            aligned = indexed(aligned, "fips")
    n, s, i, codes, matrices, continuous_fit, weekly_fit = replay
    case_counts(weekly_fit).to_csv(OUT / "reported_cases.csv", index=False, float_format="%.6f")
    if (
        len(np.unique(codes)) != len(codes)
        or not np.isfinite(n).all()
        or not ((n > 0) & (s >= 0) & (i >= 0) & (s + i <= n)).all()
    ):
        raise ValueError("Invalid initial replay counts or duplicate county keys")
    for matrix in matrices:
        rows = np.asarray(matrix.sum(axis=1)).ravel()
        if (
            matrix.shape != (len(n), len(n))
            or not (np.isfinite(matrix.data) & (matrix.data >= 0)).all()
            or (~(np.isclose(rows, 1) | np.isclose(rows, 0))).any()
        ):
            raise ValueError("Invalid mobility weights")
    if raw:
        proxies, features, common = county_table(codes, n)
        aligned = proxies.join(features)
    else:
        np.testing.assert_array_equal(aligned.index, codes)
        np.testing.assert_array_equal(aligned.population, n)
        proxies = aligned[["masking", "covid_nonhesitancy", "flu_uptake"]]
        features = aligned.drop(
            columns=[
                *proxies,
                "population",
                "all_proxies_observed",
                *[name + "_response" for name in proxies],
            ]
        )
        common = proxies.notna().all(axis=1).to_numpy()
    targets = {}
    aligned["population"] = n
    aligned["all_proxies_observed"] = common
    for name, values in proxies.items():
        target = np.full(len(codes), 0.5)
        target[common] = (rankdata(values[common]) - 0.5) / common.sum()
        targets[name] = target
        aligned[name + "_response"] = target
    aligned.to_csv(OUT / "county_inputs.csv", index_label="fips")
    pooled = aggregation(codes, n, matrices)
    border_check(proxies, features, common, adjacency)
    state_test = resolution_check(codes, n, matrices, pooled, reports, continuous_fit)
    if args.pack_inputs:
        pack_inputs(aligned, reports)
    manifest = dict(
        simulator_parity="passed",
        n_counties=len(n),
        n_common=int(common.sum()),
        common_population_share=n[common].sum() / n.sum(),
        observed_by_proxy=proxies.notna().sum().to_dict(),
        min_proxy=proxies.min().to_dict(),
        max_proxy=proxies.max().to_dict(),
        windows={
            "replay": "September 7 through November 29, 2020",
            "forecast_holdout": "November 2 through November 29, 2020",
        },
        resolution_test=state_test,
        draws=args.draws,
        iterations=args.iterations,
        baseline_response=0.5,
        budget_units="weekly mean dose per resident",
        rate_units="daily transmission hazard coefficient",
        missing_proxy="neutral 0.5 in all worlds outside the common observed set",
        allocation_scenarios=[dict(weekly_dose=dose, daily_beta=beta) for dose, beta in SCENARIOS],
        high_transmission_start="At fixed beta 0.6 and 0.8, lift the statewide SIR schedule "
        "under the planner's information to the feasible county dose set.",
        reported_eligible_cases=int(weekly_fit.observed.sum()),
        modeled_no_added_intervention=float(weekly_fit.modeled_all_counties.sum()),
        software={name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn")},
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)
    if not args.diagnostics_only:
        allocation_check(
            targets,
            features.drop(columns="EP_MINRTY"),
            common,
            n,
            s,
            i,
            matrices,
            pooled,
            weekly_fit,
            args.iterations,
            args.draws,
        )


if __name__ == "__main__":
    main()
