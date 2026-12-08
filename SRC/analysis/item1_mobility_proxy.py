"""Item 1: mobility as the behavioral proxy, which masking never could be.

The masking proxy has a defect no statistic can repair: it is a single
self-reported cross-section collected in July 2020, before the simulation
window opens on 2020-09-07, so it carries no within-county variation over time.
Stage 1's closure names that as the missing ingredient. The GeoDS/SafeGraph
weekly county-to-county flow files (Kang et al., Scientific Data 2020) already
in data/raw/midterm_mobility cover exactly 2020-09-07 to 2020-11-23, county by
county, week by week. They supply precisely what masking cannot.

So this is not a box to tick. It is the test that decides whether the dead-end
verdict belongs to one weak proxy or to behavioral proxies of this kind. Two
indices are built, both oriented so that HIGHER MEANS MORE CAUTIOUS:

  stay_share  = within-county flow / total outflow  (staying local)
  neg_travel  = -(outgoing flow per capita)         (not travelling)

Three analyses:

A. Panel falsification with COUNTY fixed effects. Masking could only be tested
   within states; a time-varying index can be tested within counties, which
   absorbs every fixed county attribute -- demography, density, climate,
   baseline reporting, policy regime -- and asks whether a county transmits less in
   the weeks when it moves less. This is strictly stronger than Stage 1.
B. Substitution into the planner, so the belief arms are re-measured on a
   proxy nobody can call weak. Reported under both the rank and raw transforms,
   because Stage 3 showed the rank transform is what created the masking
   belief effect in the first place.
C. The index's own variance structure: ICC between states, and within-county
   temporal spread, documenting the contrast with masking's ICC of 0.563.

Amendment 1 still binds. Even a clean positive here identifies a transmission
LEVEL, not the response SLOPE the optimizer consumes, because no county in the
record received a dose. A positive narrows the dead-end argument to the
assumption failure; it does not reopen the path.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata, spearmanr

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
from epidemic.replay_inputs import (DRAWS, ITERATIONS, REFERENCE, TRIAL_SEED,  # noqa: E402
                                    Replay, planner, predict, state_mean_response,
                                    svi_features, uniform_draws)
from stage01 import PSEUDO, cluster_bootstrap, icc, predict_week, slope  # noqa: E402
from stage3 import (CALIBRATION, DOSE, GAMMA, build_periods, refit_weekly,  # noqa: E402
                    simulate_by_state, state_action_optimize)

OUT = ROOT / "outputs/item1_mobility_proxy"
FLOWS = ROOT / "data/raw/midterm_mobility"
DATES = ["2020_09_07", "2020_09_14", "2020_09_21", "2020_09_28", "2020_10_05",
         "2020_10_12", "2020_10_19", "2020_10_26", "2020_11_02", "2020_11_09",
         "2020_11_16", "2020_11_23"]
BENCHMARK = 1 - np.exp(-DOSE)
CELLS = [("stay_share", "rank", 0.0), ("stay_share", "rank", 0.4314),
         ("neg_travel", "rank", 0.0), ("neg_travel", "rank", 0.4314),
         ("stay_share", "raw", 0.0), ("neg_travel", "raw", 0.0)]
CONTRASTS = [("action", "state_action_state", "state_mean"),
             ("belief_oracle", "exact_county_scores", "state_mean"),
             ("belief_obtainable", "county_predictor", "state_mean")]


def build_indices(fips, n):
    """Weekly stay-local share and outgoing flow per capita, per county."""
    position = pd.Series(np.arange(len(fips)), index=fips)
    stay = np.full((len(DATES), len(fips)), np.nan)
    away = np.full((len(DATES), len(fips)), np.nan)
    for week, date in enumerate(DATES):
        frame = pd.read_csv(FLOWS / f"{date}.csv", usecols=["geoid_o", "geoid_d", "pop_flows"],
                            dtype={"geoid_o": str, "geoid_d": str})
        frame["row"] = frame.geoid_o.map(position)
        frame = frame.loc[frame.row.notna()]
        rows = frame.row.to_numpy(int)
        flows = frame.pop_flows.to_numpy(float)
        local = (frame.geoid_o.to_numpy() == frame.geoid_d.to_numpy())
        total = np.bincount(rows, weights=flows, minlength=len(fips))
        inside = np.bincount(rows[local], weights=flows[local], minlength=len(fips))
        with np.errstate(invalid="ignore", divide="ignore"):
            stay[week] = np.where(total > 0, inside / total, np.nan)
        away[week] = np.where(total > 0, (total - inside) / n, np.nan)
        print(f"  {date}: {len(frame):,} flow rows, "
              f"stay share mean {np.nanmean(stay[week]):.4f}, "
              f"trips per capita mean {np.nanmean(away[week]):.3f}", flush=True)
    return dict(stay_share=stay, neg_travel=-away)


def transform(values, kind):
    """Map an index to a non-negative responsiveness surface on [0, 1]."""
    finite = np.isfinite(values)
    out = np.zeros_like(values, dtype=float)
    if kind == "rank":
        out[finite] = (rankdata(values[finite]) - .5) / finite.sum()
        out[~finite] = .5
        return out
    low, high = np.nanmin(values), np.nanmax(values)
    out[finite] = (values[finite] - low) / (high - low)
    out[~finite] = np.nanmean(out[finite])
    return out


def demean(values, labels, weights):
    frame = pd.DataFrame(dict(v=values, w=weights, g=labels))
    frame["wv"] = frame.v * frame.w
    totals = frame.groupby("g")[["wv", "w"]].sum()
    means = (totals.wv / totals.w).reindex(frame.g).to_numpy()
    return values - means


def two_way(values, first, second, weights, rounds=60):
    out = values.copy()
    for _ in range(rounds):
        out = demean(demean(out, first, weights), second, weights)
    return out


def panel_regression(theta, index_values, county, week, state, weights, groups):
    """Weighted slope of transmission on the index under four FE structures."""
    specs = {}
    specs["pooled"] = (theta, index_values)
    specs["week_fe"] = (demean(theta, week, weights), demean(index_values, week, weights))
    specs["county_fe"] = (demean(theta, county, weights),
                          demean(index_values, county, weights))
    specs["county_week_fe"] = (two_way(theta, county, week, weights),
                               two_way(index_values, county, week, weights))
    records = []
    for name, (y, x) in specs.items():
        point = slope(y, x, weights)
        draws = cluster_bootstrap(
            lambda rows, tags: slope(y[rows], x[rows], weights[rows]),
            state, groups, 400, 20201207)
        low, high = np.nanquantile(draws, [.025, .975])
        spread = float(np.nanpercentile(x, 95) - np.nanpercentile(x, 5))
        records.append(dict(specification=name, slope=float(point),
                            ci_low=float(low), ci_high=float(high),
                            regressor_spread_p5_p95=spread,
                            implied_pct=float(100 * point * spread),
                            implied_pct_low=float(100 * min(low, high) * spread),
                            implied_pct_high=float(100 * max(low, high) * spread),
                            excludes_zero=bool(low > 0 or high < 0)))
    return pd.DataFrame(records)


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
        s0, i0 = initial["s"].astype(float), initial["i"].astype(float)
    index, labels = pd.factorize(np.asarray([code[:2] for code in fips]))
    groups = len(labels)
    fitted = pd.read_csv(CALIBRATION / "weekly_tracking_fit.csv")
    beta_published = fitted.beta.to_numpy()
    share_published = float(fitted.mobility_share.iloc[0])

    print("=== building weekly mobility indices from GeoDS flows ===", flush=True)
    indices = build_indices(fips, n)

    # --- C: variance structure, against masking's ICC of 0.563 ---
    mask = pd.read_csv(ROOT / "data/raw/nyt_mask_use.csv",
                       dtype={"COUNTYFP": str}).set_index("COUNTYFP")
    july = (mask.ALWAYS + mask.FREQUENTLY + .5 * mask.SOMETIMES).reindex(fips).to_numpy()
    structure = []
    print("\n=== variance structure ===", flush=True)
    for name, values in indices.items():
        mean_level = np.nanmean(values, axis=0)
        usable = np.isfinite(mean_level)
        point = icc(mean_level[usable], index[usable], groups, n[usable])
        within = float(np.nanmean(np.nanstd(values, axis=0)))
        between = float(np.nanstd(mean_level))
        structure.append(dict(index=name, icc_between_states=float(point),
                              sd_cross_sectional=between,
                              sd_within_county_over_time=within,
                              temporal_to_spatial=within / between if between else np.nan,
                              spearman_with_masking=float(spearmanr(
                                  mean_level[usable], july[usable]).statistic),
                              counties_usable=int(usable.sum())))
        print(f"  {name}: ICC {point:.4f}  cross-sectional sd {between:.4f}  "
              f"within-county temporal sd {within:.4f}  "
              f"rho with masking {structure[-1]['spearman_with_masking']:+.3f}",
              flush=True)
    pd.DataFrame(structure).to_csv(OUT / "variance_structure.csv", index=False)

    # --- A: panel falsification with county fixed effects ---
    print("\n=== panel falsification, 12 weeks x 3133 counties ===", flush=True)
    theta = np.full((12, len(n)), np.nan)
    for week, (s, i, matrix, observed) in enumerate(periods):
        predicted = predict_week(s, i, matrix, beta_published[week],
                                 share_published, n)
        actual = np.nansum(observed, axis=0)
        valid = np.isfinite(observed).all(axis=0) & np.isfinite(actual)
        theta[week][valid] = np.log((actual[valid] + PSEUDO) /
                                    (predicted[valid] + PSEUDO))
    county_grid, week_grid = np.meshgrid(np.arange(len(n)), np.arange(12))
    panels = []
    for name, values in indices.items():
        usable = np.isfinite(theta) & np.isfinite(values)
        print(f"\n  {name}: {usable.sum():,} county-weeks "
              f"({100 * usable.mean():.1f}% of the grid)", flush=True)
        frame = panel_regression(
            theta[usable], values[usable], county_grid[usable], week_grid[usable],
            index[county_grid[usable]], n[county_grid[usable]], groups)
        frame.insert(0, "index", name)
        panels.append(frame)
        for _, row in frame.iterrows():
            print(f"    {row.specification:16s} slope {row.slope:+.5f} "
                  f"[{row.ci_low:+.5f}, {row.ci_high:+.5f}]  implied "
                  f"{row.implied_pct:+.2f}% [{row.implied_pct_low:+.2f}, "
                  f"{row.implied_pct_high:+.2f}]  "
                  f"{'SIGNIFICANT' if row.excludes_zero else 'null'}", flush=True)
    panel = pd.concat(panels, ignore_index=True)
    panel.to_csv(OUT / "panel_regressions.csv", index=False)
    within = panel[panel.specification.isin(["county_fe", "county_week_fe"])]
    survives = bool((within.excludes_zero & (within.slope < 0)).any())
    print(f"\nwithin-county association in the expected direction: {survives}", flush=True)
    print(f"model benchmark to beat: {100 * BENCHMARK:.1f}% hazard reduction", flush=True)

    # --- B: substitution into the planner ---
    features = svi_features(fips, n, ROOT / "data/raw")
    states = [code[:2] for code in fips]
    betas, summaries, inference = {}, [], []
    print("\n=== planner substitution ===", flush=True)
    for name, kind, share in CELLS:
        if share not in betas:
            betas[share] = refit_weekly(periods, share, n)
        beta = betas[share]
        surface = transform(np.nanmean(indices[name], axis=0), kind)
        replay = Replay(n=n, s=s0, i=i0, fips=fips, matrices=matrices,
                        beta=beta, mobility=share)
        cell = f"{name}_{kind}_m{share}"
        print(f"\n--- {cell} --- surface mean {surface.mean():.4f} "
              f"sd {surface.std():.4f} ICC {icc(surface, index, groups, n):.4f} "
              f"peakR0 {beta.max() / GAMMA:.3f}", flush=True)
        plan = planner(replay, ITERATIONS)
        beliefs = {"epidemic_only": np.full(len(n), REFERENCE),
                   "state_mean": state_mean_response(surface, n, fips),
                   "county_predictor": predict(surface, features, states),
                   "exact_county_scores": surface}
        schedules = {arm: plan(belief, (), dose=DOSE)
                     for arm, belief in beliefs.items()}
        schedules["state_action_state"] = state_action_optimize(
            replay, beliefs["state_mean"], index, groups, DOSE, ITERATIONS,
            "recipient")
        uniforms = [uniform_draws(replay, seed)
                    for seed in range(TRIAL_SEED, TRIAL_SEED + DRAWS)]
        per_state, totals = {}, {}
        for arm, schedule in schedules.items():
            np.testing.assert_allclose(schedule @ n, DOSE * n.sum(), rtol=1e-8,
                                       err_msg=f"{cell}/{arm} violates the budget")
            counts = np.asarray([simulate_by_state(schedule, surface, replay, u,
                                                   index, groups, "recipient")
                                 for u in uniforms])
            per_state[arm], totals[arm] = counts, counts.sum(axis=1)
        base = totals["epidemic_only"].mean()
        for arm in schedules:
            gain = base - totals[arm].mean()
            summaries.append(dict(cell=cell, index=name, kind=kind, mobility=share,
                                  policy=arm, mean_infections=float(totals[arm].mean()),
                                  gain=float(gain), gain_pct=float(100 * gain / base)))
            print(f"  {arm:22s} {totals[arm].mean():>12,.0f} {100 * gain / base:>8.3f}%",
                  flush=True)
        for factor, treatment, control in CONTRASTS:
            clustered = state_sign_flip_randomization(per_state[treatment],
                                                      per_state[control],
                                                      replicates=10000)
            bound = clustered_equivalence(per_state[treatment], per_state[control])
            inference.append(dict(cell=cell, index=name, kind=kind, mobility=share,
                                  factor=factor,
                                  contrast=f"{treatment}_vs_{control}",
                                  difference=bound["total_difference"],
                                  state_p=clustered["p_value"],
                                  clustered_bound=bound["bound"]))
            print(f"  {factor:18s} diff {bound['total_difference']:>11,.0f}  "
                  f"state p={clustered['p_value']:.4f}  "
                  f"bound {bound['bound']:>10,.0f}", flush=True)
        pd.DataFrame(summaries).to_csv(OUT / "summary.csv", index=False)
        pd.DataFrame(inference).to_csv(OUT / "inference.csv", index=False)

    tests = pd.DataFrame(inference)
    obtainable = tests[tests.factor == "belief_obtainable"]
    oracle = tests[tests.factor == "belief_oracle"]
    print("\n" + tests[["cell", "factor", "difference", "state_p",
                        "clustered_bound"]].to_string(
        index=False, float_format=lambda v: f"{v:,.0f}"), flush=True)
    print(f"\nobtainable belief detectable in any cell: "
          f"{bool((obtainable.state_p < .05).any())}", flush=True)
    print(f"oracle belief detectable in any cell: "
          f"{bool((oracle.state_p < .05).any())}", flush=True)
    (OUT / "manifest.json").write_text(json.dumps(dict(
        indices=list(indices), cells=[list(c) for c in CELLS], dose=DOSE,
        iterations=ITERATIONS, paired_draws=DRAWS, benchmark_hazard=float(BENCHMARK),
        within_county_association_survives=survives,
        obtainable_detectable=bool((obtainable.state_p < .05).any()),
        oracle_detectable=bool((oracle.state_p < .05).any()),
        source="GeoDS/SafeGraph weekly county-to-county flows, Kang et al. 2020",
        note="Amendment 1 still binds: this identifies a transmission level, "
             "not the response slope the optimizer consumes",
    ), indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
