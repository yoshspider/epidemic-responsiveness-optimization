"""Is the mobility index a responsiveness proxy, or a density proxy in disguise?

The planner substitution shows the mobility surface doubling the oracle belief
effect and -- for the first time anywhere in this project -- making the
OBTAINABLE ridge predictor statistically detectable. Two readings:

  (i) mobility is simply a better behavioral proxy than masking, or
  (ii) the index is substantially a measure of county self-containment, which
       tracks population, density and urbanicity, so handing the planner the
       "true" surface hands it hazard information through the back door --
       and Stage 4 established that hazard information is the valuable thing.

Reading (ii) is mechanically plausible: stay_share is the within-county share
of flows, which is high for a large self-contained metro and low for a small
rural county next to one. If it holds, the apparent rescue of the belief
channel is a confound, not a result, and the dead end closes harder rather
than reopening.

The discriminating evidence is how predictable each surface is from
demographics alone, and how strongly each correlates with the epidemic state.
Masking's held-out ridge accuracy is r = 0.683 population-weighted.
"""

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

from epidemic.replay_inputs import predict, svi_features  # noqa: E402
from item1_mobility_proxy import build_indices  # noqa: E402
from stage01 import icc  # noqa: E402

OUT = ROOT / "outputs/item1_mobility_proxy"
CALIBRATION = ROOT / "outputs/weekly_case_calibration"


def weighted_r(x, y, w):
    w = w / w.sum()
    xc, yc = x - x @ w, y - y @ w
    return float((w @ (xc * yc)) / np.sqrt((w @ xc ** 2) * (w @ yc ** 2)))


def main():
    counties = pd.read_csv(ROOT / "data/transformed/census_population_2019.csv",
                           dtype={"fips": str})
    reports = pd.read_csv(ROOT / "data/transformed/nyt_daily_reports.csv",
                          dtype={"fips": str}, usecols=["fips"])
    counties = counties.loc[counties.fips.isin(reports.fips)].sort_values(
        "fips").reset_index(drop=True)
    n = counties.population.to_numpy(float)
    fips = counties.fips.to_numpy()
    index, labels = pd.factorize(np.asarray([code[:2] for code in fips]))
    groups = len(labels)
    states = [code[:2] for code in fips]
    features = svi_features(fips, n, ROOT / "data/raw")
    with np.load(CALIBRATION / "initial_replay.npz") as initial:
        s0, i0 = initial["s"].astype(float), initial["i"].astype(float)
    fitted = pd.read_csv(CALIBRATION / "weekly_tracking_fit.csv")
    matrix = sparse.load_npz(CALIBRATION / "mobility_0.npz")
    share = float(fitted.mobility_share.iloc[0])
    prevalence = i0 / n
    hazard = fitted.beta.iloc[0] * ((1 - share) * prevalence +
                                    share * (matrix @ prevalence))

    mask = pd.read_csv(ROOT / "data/raw/nyt_mask_use.csv",
                       dtype={"COUNTYFP": str}).set_index("COUNTYFP")
    july = (mask.ALWAYS + mask.FREQUENTLY + .5 * mask.SOMETIMES).reindex(fips).to_numpy()
    indices = build_indices(fips, n)
    surfaces = {"masking": july}
    for name, values in indices.items():
        surfaces[name] = np.nanmean(values, axis=0)

    # svi_features stores log_density = log1p(n / AREA_SQMI), so density itself
    # is expm1 of that column; AREA_SQMI has already been popped.
    density = np.expm1(features.log_density.to_numpy())
    rows = []
    print("\n=== what each surface actually measures ===", flush=True)
    for name, raw in surfaces.items():
        usable = np.isfinite(raw)
        ranked = np.full(len(raw), .5)
        ranked[usable] = (rankdata(raw[usable]) - .5) / usable.sum()
        predicted = predict(ranked, features, states)
        rows.append(dict(
            surface=name,
            icc_between_states=float(icc(ranked[usable], index[usable], groups, n[usable])),
            rho_log_population=float(spearmanr(raw[usable], n[usable]).statistic),
            rho_density=float(spearmanr(raw[usable], density[usable],
                                        nan_policy="omit").statistic),
            rho_initial_hazard=float(spearmanr(raw[usable], hazard[usable]).statistic),
            rho_initial_prevalence=float(spearmanr(raw[usable], prevalence[usable]).statistic),
            rho_susceptible_share=float(spearmanr(raw[usable], (s0 / n)[usable]).statistic),
            rho_masking=float(spearmanr(raw[usable], july[usable]).statistic),
            ridge_holdout_r_weighted=weighted_r(predicted[usable], ranked[usable], n[usable]),
            ridge_holdout_r_unweighted=float(np.corrcoef(predicted[usable],
                                                         ranked[usable])[0, 1])))
        row = rows[-1]
        print(f"  {name:12s} ICC {row['icc_between_states']:.3f}  "
              f"rho(pop) {row['rho_log_population']:+.3f}  "
              f"rho(density) {row['rho_density']:+.3f}  "
              f"rho(hazard) {row['rho_initial_hazard']:+.3f}  "
              f"ridge r {row['ridge_holdout_r_weighted']:+.3f} weighted / "
              f"{row['ridge_holdout_r_unweighted']:+.3f} raw", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "surface_diagnostics.csv", index=False)
    reference = frame.set_index("surface").loc["masking", "ridge_holdout_r_weighted"]
    better = frame[(frame.surface != "masking") &
                   (frame.ridge_holdout_r_weighted > reference)]
    print(f"\nmasking ridge r (weighted): {reference:.3f}", flush=True)
    print(f"mobility surfaces more predictable from demographics than masking: "
          f"{len(better)} of {len(frame) - 1}", flush=True)
    print("\n-> if a mobility surface is both more demographically predictable "
          "and more hazard-correlated than masking, its apparent belief value "
          "is a confound, not a rescue", flush=True)
    print(f"\nwrote {OUT / 'surface_diagnostics.csv'}", flush=True)


if __name__ == "__main__":
    main()
