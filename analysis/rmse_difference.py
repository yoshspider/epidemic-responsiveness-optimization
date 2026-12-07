"""Can held-out data distinguish a metapopulation from independent counties?

The holdout-RMSE profile shows m = 0 losing only ~0.5% to the best share, but a
profile is not a test and an eyeballed gap is not evidence. This is the direct
comparison: per-county held-out squared Anscombe loss under each fitted model,
differenced within county, then averaged with states resampled as clusters.

Models are held fixed at their full-sample fitted transmission totals, so this
answers "given these two fitted models, can the held-out data tell them apart",
which is the identification question. It is the paired predictive comparison
used for forecast evaluation, clustered at the level the proxy varies.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import least_squares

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
from stage2 import build  # noqa: E402  identical builder, defined once

OUT = ROOT / "outputs/stage2_mobility"
CALIBRATION = ROOT / "outputs/weekly_case_calibration"
TRAIN = 8
SHARES = [0.0, 0.248, 0.4314]
PAIRS = [(0.0, 0.248), (0.0, 0.4314), (0.248, 0.4314)]
REPLICATES = 4000


def forecast(period, local, coupled, n):
    s, i, matrix, _ = period
    s, i = s.copy().astype(float), i.copy().astype(float)
    daily = []
    for _ in range(7):
        prevalence = i / n
        hazard = local * prevalence + coupled * (matrix @ prevalence)
        new = s * -np.expm1(-hazard)
        i += new - i * RECOVERY_PROBABILITY
        s -= new
        daily.append(new)
    return np.asarray(daily)


def residuals(periods, total, share, n, subset):
    return np.asarray([
        np.sqrt(forecast(periods[week], total * (1 - share), total * share, n) + .375)
        - np.sqrt(periods[week][-1] + .375) for week in subset])


def fit_total(periods, share, n, subset):
    def objective(parameters):
        values = residuals(periods, parameters[0], share, n, subset)
        return values[np.isfinite(values)].ravel()

    return float(least_squares(objective, [.2], bounds=(0, 1.5)).x[0])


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
    holdout = range(TRAIN, 12)

    loss, counts, betas = {}, None, {}
    for share in SHARES:
        total = fit_total(periods, share, n, range(TRAIN))
        betas[share] = total
        values = residuals(periods, total, share, n, holdout)
        mask = np.isfinite(values)
        squared = np.where(mask, values ** 2, 0.)
        per_county = squared.sum(axis=(0, 1))
        valid = mask.sum(axis=(0, 1))
        counts = valid if counts is None else counts
        loss[share] = np.divide(per_county, valid, out=np.full(len(n), np.nan),
                                where=valid > 0)
        pooled = np.sqrt(squared.sum() / mask.sum())
        print(f"m={share:<7.4f} beta_total {total:.5f}  holdout RMSE {pooled:.5f}",
              flush=True)

    usable = np.isfinite([loss[share] for share in SHARES]).all(axis=0) & (counts > 0)
    print(f"\n{int(usable.sum())}/{len(n)} counties with valid held-out days in all models",
          flush=True)
    members = [np.flatnonzero((index == group) & usable) for group in range(groups)]
    members = [m for m in members if len(m) > 0]
    rng = np.random.default_rng(20201207)
    picks = rng.integers(0, len(members), size=(REPLICATES, len(members)))

    records = []
    print(f"\nPaired held-out loss difference, {len(members)} state clusters, "
          f"{REPLICATES} replicates\n", flush=True)
    for left, right in PAIRS:
        difference = loss[left] - loss[right]
        weight = n * usable
        point = float(np.nansum(difference * weight) / weight.sum())
        draws = np.empty(REPLICATES)
        for replicate in range(REPLICATES):
            rows = np.concatenate([members[pick] for pick in picks[replicate]])
            w = n[rows]
            draws[replicate] = np.sum(difference[rows] * w) / w.sum()
        low, high = np.quantile(draws, [.025, .975])
        p = 2 * min(float((draws <= 0).mean()), float((draws >= 0).mean()))
        rmse_left = np.sqrt(np.nansum(loss[left] * weight) / weight.sum())
        rmse_right = np.sqrt(np.nansum(loss[right] * weight) / weight.sum())
        records.append(dict(
            share_a=left, share_b=right, loss_difference=point,
            ci_low=float(low), ci_high=float(high), bootstrap_p=p,
            excludes_zero=bool(low > 0 or high < 0),
            rmse_a=float(rmse_left), rmse_b=float(rmse_right),
            rmse_difference_pct=float(100 * (rmse_left / rmse_right - 1))))
        print(f"m={left:<7.4f} vs m={right:<7.4f}  loss diff {point:+.5f} "
              f"95% CI [{low:+.5f}, {high:+.5f}]  p={p:.4f}  "
              f"RMSE {rmse_left:.5f} vs {rmse_right:.5f} "
              f"({100 * (rmse_left / rmse_right - 1):+.2f}%)", flush=True)

    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "rmse_difference_bootstrap.csv", index=False)
    distinguishable = frame.set_index(["share_a", "share_b"]).excludes_zero
    verdict = bool(distinguishable.loc[(0.0, 0.4314)])
    print(f"\nheld-out data distinguish m=0 from the production m=0.4314: {verdict}",
          flush=True)
    print("-> metapopulation coupling IS supported by out-of-sample prediction"
          if verdict else
          "-> DECISION RULE: coupling is NOT identified; report spatial claims "
          "across the whole interval", flush=True)
    (OUT / "rmse_difference_manifest.json").write_text(json.dumps(dict(
        shares=SHARES, pairs=[list(p) for p in PAIRS], replicates=REPLICATES,
        clusters=len(members), counties_used=int(usable.sum()),
        beta_total=dict((str(k), v) for k, v in betas.items()),
        production_distinguishable_from_zero=verdict,
        note="models fixed at full-sample fits; paired per-county held-out "
             "squared Anscombe loss; states resampled as clusters",
    ), indent=2))
    print(f"\nwrote {OUT / 'rmse_difference_bootstrap.csv'}", flush=True)


if __name__ == "__main__":
    main()
