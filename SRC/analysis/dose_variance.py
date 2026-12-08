"""Where does the optimal allocation vary, and where does the proxy vary?

The resolution results say action resolution dominates belief resolution and
that a state-level proxy cannot reach the county-level component. Both follow
from a single geometric fact if it holds: the optimal dose varies mostly
*within* states while the responsiveness proxy varies mostly *between* them.

This decomposes the population-weighted variance of each quantity into
between-state and within-state parts (the ICC), and then -- the sharper test --
measures how well the predictor tracks the truth *after removing state means*.
A predictor that is really a state detector will have a high overall
correlation and a near-zero within-state correlation.

No simulation: everything is read from the stored plans.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

#: The repository root. Defaults to this script's parent directory so the
#: script runs as `python analysis/<name>.py` from anywhere; an explicit path
#: may still be passed as the first argument.
ROOT = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1])
if not (ROOT / "epidemic").is_dir():
    raise SystemExit(f"{ROOT} is not the repository root: no epidemic/ package")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from epidemic.replay_inputs import load_replay, masking_truth  # noqa: E402

COLD = ROOT / "outputs/phase2_cold_baseline/plans.npz"
GRID = ROOT / "outputs/phase2_state_resolution/plans.npz"
OUT = ROOT / "outputs/phase3_dose_variance"


def decompose(values, index, groups, weights):
    """Population-weighted between/within-state variance decomposition."""
    values = np.asarray(values, dtype=float)
    w = weights / weights.sum()
    mean = float(values @ w)
    group_weight = np.bincount(index, weights=w, minlength=groups)
    group_mean = np.divide(np.bincount(index, weights=w * values, minlength=groups),
                           group_weight, out=np.zeros(groups), where=group_weight > 0)
    between = float(group_weight @ (group_mean - mean) ** 2)
    within = float(w @ (values - group_mean[index]) ** 2)
    total = between + within
    return dict(mean=mean, sd=float(np.sqrt(total)),
                between_sd=float(np.sqrt(between)), within_sd=float(np.sqrt(within)),
                icc=float(between / total) if total > 0 else np.nan)


def demean(values, index, groups, weights):
    """Remove population-weighted state means."""
    values = np.asarray(values, dtype=float)
    group_weight = np.bincount(index, weights=weights, minlength=groups)
    group_mean = np.divide(np.bincount(index, weights=weights * values, minlength=groups),
                           group_weight, out=np.zeros(groups), where=group_weight > 0)
    return values - group_mean[index]


def weighted_corr(a, b, weights):
    w = weights / weights.sum()
    a = a - a @ w
    b = b - b @ w
    denominator = np.sqrt((w @ a ** 2) * (w @ b ** 2))
    return float((w @ (a * b)) / denominator) if denominator > 0 else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    replay = load_replay(ROOT / "outputs/weekly_case_calibration")
    truth = masking_truth(replay.fips, ROOT / "data/raw")
    index, labels = pd.factorize(np.asarray([code[:2] for code in replay.fips]))
    groups = len(labels)
    n = replay.n
    cold, grid = np.load(COLD), np.load(GRID)
    predicted = cold["predicted"]

    prevalence = replay.i / n
    coupled = np.asarray([(1 - replay.mobility) * prevalence
                          + replay.mobility * (matrix @ prevalence)
                          for matrix in replay.matrices]).mean(axis=0)

    quantities = {
        "responsiveness_truth": truth,
        "responsiveness_predicted": predicted,
        "initial_prevalence": prevalence,
        "susceptible_share": replay.s / n,
        "hazard_driver": coupled,
        "log_population": np.log(n),
    }
    for source, arms in ((cold, ["epidemic_only", "state_mean", "county_predictor",
                                 "exact_county_scores"]),
                         (grid, ["state_action_county"])):
        for arm in arms:
            if arm in source.files:
                quantities[f"dose_{arm}"] = source[arm].mean(axis=0)

    rows = []
    for name, values in quantities.items():
        record = decompose(values, index, groups, n)
        record["quantity"] = name
        rows.append(record)
    frame = pd.DataFrame(rows)[["quantity", "mean", "sd", "between_sd", "within_sd", "icc"]]
    frame.to_csv(OUT / "variance_decomposition.csv", index=False)
    print("Population-weighted variance decomposition (ICC = between-state share)\n")
    print(frame.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)

    weekly = [decompose(cold["exact_county_scores"][week], index, groups, n)["icc"]
              for week in range(replay.weeks)]
    print(f"\noracle dose ICC by week: min {min(weekly):.4f} max {max(weekly):.4f}", flush=True)

    pairs = [("responsiveness_predicted", "responsiveness_truth"),
             ("dose_exact_county_scores", "responsiveness_truth"),
             ("dose_exact_county_scores", "hazard_driver"),
             ("dose_epidemic_only", "hazard_driver"),
             ("dose_exact_county_scores", "dose_epidemic_only")]
    correlations = []
    for a, b in pairs:
        if a not in quantities or b not in quantities:
            continue
        overall = weighted_corr(quantities[a], quantities[b], n)
        within = weighted_corr(demean(quantities[a], index, groups, n),
                               demean(quantities[b], index, groups, n), n)
        correlations.append(dict(x=a, y=b, overall_r=overall, within_state_r=within,
                                 retained_pct=100 * within / overall if overall else np.nan))
    pairs_frame = pd.DataFrame(correlations)
    pairs_frame.to_csv(OUT / "within_state_correlations.csv", index=False)
    print("\nPopulation-weighted correlations, overall vs after removing state means\n")
    print(pairs_frame.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)

    truth_icc = frame.loc[frame.quantity == "responsiveness_truth", "icc"].iloc[0]
    dose_icc = frame.loc[frame.quantity == "dose_exact_county_scores", "icc"].iloc[0]
    (OUT / "manifest.json").write_text(json.dumps(dict(
        counties=len(n), states=groups, weighting="county population",
        responsiveness_icc=float(truth_icc), oracle_dose_icc=float(dose_icc),
        oracle_dose_icc_weekly=[float(v) for v in weekly],
        predictor_within_state_r=float(pairs_frame.loc[0, "within_state_r"]),
        predictor_overall_r=float(pairs_frame.loc[0, "overall_r"]),
    ), indent=2))
    print(f"\nresponsiveness ICC {truth_icc:.4f} vs oracle dose ICC {dose_icc:.4f}", flush=True)
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
