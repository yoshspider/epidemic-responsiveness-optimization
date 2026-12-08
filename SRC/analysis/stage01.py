"""Stage 0 and Stage 1 of the pre-registered plan.

Stage 0 asks whether the percentile-rank transform is manufacturing the
between-state structure the mechanism argument rests on, by comparing the ICC
of the raw masking fraction, its logit, and its percentile rank.

Stage 1 is the falsification test. The project assumes county masking indexes
county responsiveness but has never confronted that with data. A necessary
condition is that masking predicts realized county transmission: a county whose
residents mask more should transmit less, intervention or no intervention. Two
independent estimates of county transmission are built -- a model-consistent
multiplicative deviation theta_i, and a model-free Cori R_t -- and both are
regressed on masking with and without state fixed effects, with state-clustered
inference.

Note what this can and cannot settle. It tests whether masking indexes a
transmission *level*. The model's p_i is a *slope*: how strongly a county
responds to intervention. With no county in the record having received a dose,
that slope is unidentified from these data whatever this stage returns. A
failure here is decisive against the proxy; a success is necessary but not
sufficient.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist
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

from epidemic.responsiveness_mechanisms import RECOVERY_PROBABILITY  # noqa: E402

OUT = ROOT / "outputs/stage01_falsification"
CALIBRATION = ROOT / "outputs/weekly_case_calibration"
WEEKS = pd.date_range("2020-09-07", periods=12, freq="7D")
TRAIN = 8
PSEUDO = 5.0
#: Hazard reduction the model attributes to responsiveness across the full
#: percentile range at the production dose: 1 - exp(-1 * 0.10712) = 10.2%.
BENCHMARK = 1 - np.exp(-0.10712465128295336)


def icc(values, index, groups, weights):
    w = weights / weights.sum()
    mean = values @ w
    group_weight = np.bincount(index, weights=w, minlength=groups)
    group_mean = np.divide(np.bincount(index, weights=w * values, minlength=groups),
                           group_weight, out=np.zeros(groups), where=group_weight > 0)
    between = group_weight @ (group_mean - mean) ** 2
    within = w @ (values - group_mean[index]) ** 2
    return between / (between + within) if between + within > 0 else np.nan


def demean(values, index, groups, weights):
    group_weight = np.bincount(index, weights=weights, minlength=groups)
    group_mean = np.divide(np.bincount(index, weights=weights * values, minlength=groups),
                           group_weight, out=np.zeros(groups), where=group_weight > 0)
    return values - group_mean[index]


def slope(y, x, weights):
    w = weights / weights.sum()
    xc, yc = x - x @ w, y - y @ w
    variance = w @ xc ** 2
    return float((w @ (xc * yc)) / variance) if variance > 0 else np.nan


def build_periods(counties, reports, n):
    counts = reports.pivot(index="date", columns="fips", values="cases").sort_index()
    counts = counts.reindex(columns=counties.fips).ffill().fillna(0)
    targets = reports.assign(target=reports.reported_incidence.where(
        reports.reported_incidence.ge(0) & ~reports.date_gap))
    targets = targets.pivot(index="date", columns="fips", values="target")
    periods = []
    for start in WEEKS[:TRAIN]:
        recent = counts.loc[start - pd.Timedelta(days=1)].to_numpy()
        removed = counts.loc[start - pd.Timedelta(days=8)].to_numpy()
        valid = (recent >= removed) & (recent <= n) & (removed >= 0)
        cumulative = np.clip(recent, 0, n)
        infected = cumulative - np.clip(removed, 0, cumulative)
        observed = targets.reindex(index=pd.date_range(start, periods=7),
                                   columns=counties.fips).to_numpy(copy=True)
        observed[:, ~valid] = np.nan
        periods.append((n - cumulative, infected, observed, valid))
    return periods, targets


def predict_week(s, i, matrix, beta, mobility, n):
    s, i = s.copy().astype(float), i.copy().astype(float)
    total = np.zeros(len(n))
    local, coupled = beta * (1 - mobility), beta * mobility
    for _ in range(7):
        prevalence = i / n
        hazard = local * prevalence + coupled * (matrix @ prevalence)
        new = s * -np.expm1(-hazard)
        i += new - i * RECOVERY_PROBABILITY
        s -= new
        total += new
    return total


def cori_reproduction(targets, fips, start, end, mean=6.5, sd=4.0, horizon=21):
    """Cori-style R over a window: total incidence over total infectiousness."""
    daily = targets.reindex(columns=fips).fillna(0).clip(lower=0)
    smooth = daily.rolling(7, min_periods=1, center=True).mean()
    shape = (mean / sd) ** 2
    scale = sd ** 2 / mean
    edges = gamma_dist.cdf(np.arange(horizon + 1), a=shape, scale=scale)
    weights = np.diff(edges)
    weights /= weights.sum()
    values = smooth.to_numpy()
    dates = smooth.index
    infectiousness = np.zeros_like(values)
    for lag in range(1, horizon + 1):
        infectiousness[lag:] += weights[lag - 1] * values[:-lag]
    window = (dates >= start) & (dates <= end)
    numerator = values[window].sum(axis=0)
    denominator = infectiousness[window].sum(axis=0)
    return np.divide(numerator, denominator, out=np.full(len(fips), np.nan),
                     where=denominator > 0)


def cluster_bootstrap(fit, index, groups, replicates, seed):
    """Resample states with replacement, carrying all of their counties."""
    members = [np.flatnonzero(index == group) for group in range(groups)]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(replicates):
        picks = rng.integers(0, groups, size=groups)
        rows = np.concatenate([members[pick] for pick in picks])
        tags = np.concatenate([np.full(len(members[pick]), slot)
                               for slot, pick in enumerate(picks)])
        draws.append(fit(rows, tags))
    return np.asarray(draws, dtype=float)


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
    fitted = pd.read_csv(CALIBRATION / "weekly_tracking_fit.csv")
    beta = fitted.beta.to_numpy()
    from scipy import sparse
    matrices = [sparse.load_npz(CALIBRATION / f"mobility_{week}.npz") for week in range(TRAIN)]

    mask = pd.read_csv(ROOT / "data/raw/nyt_mask_use.csv",
                       dtype={"COUNTYFP": str}).set_index("COUNTYFP")
    raw = (mask.ALWAYS + mask.FREQUENTLY + .5 * mask.SOMETIMES).reindex(fips).to_numpy()
    if not np.isfinite(raw).all():
        raise ValueError("NYT masking is missing for a county in the replay")
    index, labels = pd.factorize(np.asarray([code[:2] for code in fips]))
    groups = len(labels)
    clipped = np.clip(raw, 1e-4, 1 - 1e-4)
    transforms = {"raw_fraction": raw, "logit": np.log(clipped / (1 - clipped)),
                  "percentile_rank": (rankdata(raw) - .5) / len(raw)}

    print(f"{len(n)} counties, {groups} states")
    print(f"raw masking: mean {raw.mean():.4f} sd {raw.std():.4f} "
          f"min {raw.min():.4f} max {raw.max():.4f}\n")
    print("=== Stage 0: ICC by transform (states resampled as clusters) ===\n")
    rows = []
    for name, values in transforms.items():
        point = icc(values, index, groups, n)
        draws = cluster_bootstrap(lambda r, t: icc(values[r], t, groups, n[r]),
                                  index, groups, 2000, 20201207)
        low, high = np.nanquantile(draws, [.025, .975])
        rows.append(dict(transform=name, icc=float(point), ci_low=float(low),
                         ci_high=float(high), sd=float(values.std())))
        print(f"{name:16s} ICC {point:.4f}  95% CI [{low:.4f}, {high:.4f}]")
    stage0 = pd.DataFrame(rows)
    stage0.to_csv(OUT / "stage0_transform_icc.csv", index=False)
    rank_ci = stage0.set_index("transform").loc["percentile_rank"]
    raw_icc = stage0.set_index("transform").loc["raw_fraction", "icc"]
    inside = rank_ci.ci_low <= raw_icc <= rank_ci.ci_high
    print(f"\nraw-fraction ICC inside the rank ICC's 95% CI: {inside}")
    print("-> rank transform is NOT materially altering spatial structure"
          if inside else
          "-> DECISION RULE TRIGGERED: report raw fractions as primary")

    print("\n=== Stage 1: county transmission estimates ===\n")
    periods, targets = build_periods(counties, reports, n)
    results = {}
    for label, mobility in (("production_m0.431", float(fitted.mobility_share.iloc[0])),
                            ("no_coupling_m0", 0.0)):
        observed_total = np.zeros(len(n))
        predicted_total = np.zeros(len(n))
        weeks_valid = np.zeros(len(n))
        for week, (s, i, observed, valid) in enumerate(periods):
            predicted = predict_week(s, i, matrices[week], beta[week], mobility, n)
            actual = np.nansum(observed, axis=0)
            use = valid & np.isfinite(actual)
            observed_total[use] += actual[use]
            predicted_total[use] += predicted[use]
            weeks_valid += use
        theta = np.log((observed_total + PSEUDO) / (predicted_total + PSEUDO))
        theta -= theta @ (n / n.sum())
        results[label] = theta
        print(f"{label}: theta sd {theta.std():.4f} "
              f"ICC {icc(theta, index, groups, n):.4f} "
              f"(counties with >=6 valid weeks: {int((weeks_valid >= 6).sum())})")

    reproduction = cori_reproduction(targets, fips, WEEKS[0],
                                     WEEKS[TRAIN - 1] + pd.Timedelta(days=6))
    usable = np.isfinite(reproduction) & (reproduction > 0)
    log_r = np.full(len(n), np.nan)
    log_r[usable] = np.log(reproduction[usable])
    print(f"\nCori R: usable {int(usable.sum())}/{len(n)}, "
          f"median {np.nanmedian(reproduction):.3f}, "
          f"ICC(log R) {icc(log_r[usable], index[usable], groups, n[usable]):.4f}")
    theta = results["production_m0.431"]
    agreement = spearmanr(theta[usable], log_r[usable])
    print(f"agreement theta vs log Cori R: Spearman rho {agreement.statistic:.4f} "
          f"(p={agreement.pvalue:.3g})")

    print("\n=== Stage 1: does masking predict transmission? ===\n")
    records = []
    for outcome_name, outcome, rows_used in (
            ("theta_production", theta, np.ones(len(n), bool)),
            ("theta_no_coupling", results["no_coupling_m0"], np.ones(len(n), bool)),
            ("log_cori_r", log_r, usable)):
        for transform in ("raw_fraction", "percentile_rank"):
            x_all = transforms[transform]
            for specification in ("pooled", "state_fixed_effects"):
                def fit(r, t, _x=x_all, _y=outcome, _spec=specification, _u=rows_used):
                    keep = r[_u[r]]
                    tags = t[_u[r]]
                    y, x, w = _y[keep], _x[keep], n[keep]
                    if _spec == "state_fixed_effects":
                        y = demean(y, tags, groups, w)
                        x = demean(x, tags, groups, w)
                    return slope(y, x, w)

                base = fit(np.arange(len(n)), index)
                draws = cluster_bootstrap(fit, index, groups, 2000, 20201207)
                low, high = np.nanquantile(draws, [.025, .975])
                spread = x_all[rows_used].max() - x_all[rows_used].min()
                records.append(dict(
                    outcome=outcome_name, transform=transform,
                    specification=specification, slope=float(base),
                    ci_low=float(low), ci_high=float(high),
                    implied_range=float(base * spread),
                    range_ci_low=float(min(low, high) * spread),
                    range_ci_high=float(max(low, high) * spread),
                    excludes_zero=bool(low > 0 or high < 0)))
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "stage1_masking_regressions.csv", index=False)
    show = frame[["outcome", "transform", "specification", "slope", "ci_low", "ci_high",
                  "implied_range", "excludes_zero"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nBenchmark: the model attributes a {BENCHMARK:.3%} hazard reduction to "
          f"responsiveness\nacross the full percentile range at the production dose.")
    print("implied_range is the predicted log-transmission difference across the\n"
          "observed masking range; compare |implied_range| to that benchmark.")

    np.savez_compressed(OUT / "transmission_estimates.npz", fips=fips,
                        theta_production=theta,
                        theta_no_coupling=results["no_coupling_m0"],
                        cori_r=reproduction, masking_raw=raw,
                        masking_rank=transforms["percentile_rank"], population=n)
    (OUT / "manifest.json").write_text(json.dumps(dict(
        counties=len(n), states=groups, train_weeks=TRAIN, pseudo_count=PSEUDO,
        benchmark_hazard_reduction=float(BENCHMARK),
        generation_interval="gamma mean 6.5 d sd 4.0 d, 21-day horizon",
        rank_transform_alters_structure=bool(not inside),
        theta_vs_cori_spearman=float(agreement.statistic),
        note="theta tests a transmission LEVEL; the model's p is a response SLOPE, "
             "unidentified without intervention variation",
    ), indent=2))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
