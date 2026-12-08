"""Close the inferential gaps in Phases 2 and 3. No simulation.

Part 1 -- equivalence. The null results so far say only "we failed to reject",
which is not evidence of no effect. For every contrast this computes the
smallest margin at which equivalence holds, at the draw level and with states
resampled as clusters, so each null can be stated as "any effect larger than X
is ruled out" instead.

Part 2 -- uncertainty on the Phase 3 mechanism. The ICCs and correlations were
point estimates with no intervals. States are resampled with replacement,
carrying all of their counties, and percentile intervals are taken.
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

from epidemic.paired_tests import clustered_equivalence, equivalence_bound  # noqa: E402
from epidemic.replay_inputs import load_replay, masking_truth  # noqa: E402
from stage01 import demean, icc  # noqa: E402  identical helpers, defined once

OUT = ROOT / "outputs/phase3_closed_inference"
SOURCES = {
    "cold_baseline": (ROOT / "outputs/phase2_cold_baseline/per_state_infections.npz",
                      [("state_mean", "epidemic_only"),
                       ("county_predictor", "epidemic_only"),
                       ("exact_county_scores", "epidemic_only"),
                       ("county_predictor", "state_mean"),
                       ("exact_county_scores", "state_mean")]),
    "state_resolution": (ROOT / "outputs/phase2_state_resolution/per_state_infections.npz",
                         [("state_mean", "epidemic_only"),
                          ("exact_county_scores", "state_mean"),
                          ("state_action_state", "state_action_flat"),
                          ("state_action_county", "state_action_state"),
                          ("state_action_state", "state_mean"),
                          ("state_action_county", "exact_county_scores"),
                          ("state_model_flat", "state_action_flat"),
                          ("state_model_state", "state_action_state")]),
}
#: Margins stated in advance: 0.5% and 1% of the epidemic-only baseline, and
#: the oracle gap itself. The first two are decision-relevant thresholds; the
#: third asks whether a contrast can be ruled out as large as the whole effect
#: the study is about.
MARGINS = (17500., 35000., 197619.)


def weighted_corr(a, b, weights):
    w = weights / weights.sum()
    a, b = a - a @ w, b - b @ w
    denominator = np.sqrt((w @ a ** 2) * (w @ b ** 2))
    return (w @ (a * b)) / denominator if denominator > 0 else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    records = []
    for source, (path, contrasts) in SOURCES.items():
        if not path.exists():
            print(f"skipping {source}: {path} missing", flush=True)
            continue
        stored = np.load(path)
        print(f"\n=== {source} ===", flush=True)
        print(f"{'contrast':46s} {'difference':>11s} {'draw bound':>11s} "
              f"{'clustered bound':>16s} {'ruled out >':>12s}", flush=True)
        for treatment, control in contrasts:
            if treatment not in stored.files or control not in stored.files:
                continue
            draw = equivalence_bound(stored[treatment].sum(axis=1),
                                     stored[control].sum(axis=1))
            clustered = clustered_equivalence(stored[treatment], stored[control],
                                              margins=MARGINS)
            label = f"{treatment}_vs_{control}"
            smallest = next((m for m in MARGINS if clustered["bound"] < m), None)
            for record in (draw, clustered):
                record.update(source=source, contrast=label)
                records.append(record)
            print(f"{label:46s} {clustered['total_difference']:>11,.0f} "
                  f"{draw['bound']:>11,.0f} {clustered['bound']:>16,.0f} "
                  f"{(f'{smallest:,.0f}' if smallest else 'none'):>12s}", flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "equivalence.csv", index=False)

    replay = load_replay(ROOT / "outputs/weekly_case_calibration")
    truth = masking_truth(replay.fips, ROOT / "data/raw")
    index, labels = pd.factorize(np.asarray([code[:2] for code in replay.fips]))
    groups, n = len(labels), replay.n
    cold = np.load(ROOT / "outputs/phase2_cold_baseline/plans.npz")
    predicted = cold["predicted"]
    oracle = cold["exact_county_scores"].mean(axis=0)
    prevalence = replay.i / n
    coupled = np.asarray([(1 - replay.mobility) * prevalence
                          + replay.mobility * (matrix @ prevalence)
                          for matrix in replay.matrices]).mean(axis=0)
    members = [np.flatnonzero(index == group) for group in range(groups)]

    rng = np.random.default_rng(20201207)
    replicates = 2000
    draws = {key: [] for key in ("icc_truth", "icc_predicted", "icc_oracle_dose",
                                 "r_pred_truth", "r_pred_truth_within",
                                 "r_dose_truth", "r_dose_hazard", "icc_gap")}
    for _ in range(replicates):
        picks = rng.integers(0, groups, size=groups)
        rows = np.concatenate([members[pick] for pick in picks])
        tags = np.concatenate([np.full(len(members[pick]), slot)
                               for slot, pick in enumerate(picks)])
        w = n[rows]
        values = {"truth": truth[rows], "predicted": predicted[rows],
                  "oracle": oracle[rows], "hazard": coupled[rows]}
        icc_truth = icc(values["truth"], tags, groups, w)
        icc_oracle = icc(values["oracle"], tags, groups, w)
        draws["icc_truth"].append(icc_truth)
        draws["icc_predicted"].append(icc(values["predicted"], tags, groups, w))
        draws["icc_oracle_dose"].append(icc_oracle)
        draws["icc_gap"].append(icc_truth - icc_oracle)
        draws["r_pred_truth"].append(weighted_corr(values["predicted"], values["truth"], w))
        draws["r_pred_truth_within"].append(weighted_corr(
            demean(values["predicted"], tags, groups, w),
            demean(values["truth"], tags, groups, w), w))
        draws["r_dose_truth"].append(weighted_corr(values["oracle"], values["truth"], w))
        draws["r_dose_hazard"].append(weighted_corr(values["oracle"], values["hazard"], w))

    point = {
        "icc_truth": icc(truth, index, groups, n),
        "icc_predicted": icc(predicted, index, groups, n),
        "icc_oracle_dose": icc(oracle, index, groups, n),
        "icc_gap": icc(truth, index, groups, n) - icc(oracle, index, groups, n),
        "r_pred_truth": weighted_corr(predicted, truth, n),
        "r_pred_truth_within": weighted_corr(demean(predicted, index, groups, n),
                                             demean(truth, index, groups, n), n),
        "r_dose_truth": weighted_corr(oracle, truth, n),
        "r_dose_hazard": weighted_corr(oracle, coupled, n),
    }
    rows = []
    for key, sample in draws.items():
        sample = np.asarray(sample, dtype=float)
        low, high = np.nanquantile(sample, [.025, .975])
        rows.append(dict(quantity=key, estimate=float(point[key]),
                         ci_low=float(low), ci_high=float(high),
                         bootstrap_sd=float(np.nanstd(sample, ddof=1)),
                         replicates=replicates))
    bootstrap = pd.DataFrame(rows)
    bootstrap.to_csv(OUT / "mechanism_intervals.csv", index=False)
    print("\n=== Phase 3 mechanism, states resampled as clusters "
          f"({replicates} replicates, 95% percentile intervals) ===\n", flush=True)
    print(bootstrap.to_string(index=False, float_format=lambda v: f"{v:.4f}"), flush=True)
    (OUT / "manifest.json").write_text(json.dumps(dict(
        margins=list(MARGINS), bootstrap_replicates=replicates, clusters=groups,
        cluster_unit="state", weighting="county population",
        note="equivalence bounds are the smallest margin at which TOST rejects",
    ), indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
