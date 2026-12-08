"""State-clustered inference for every pairwise planner contrast.

Re-simulates the four stored plans while accumulating infections by state, so
the state-level sign-flip randomization test can be run on contrasts between
informed arms -- in particular county_predictor vs state_mean, which is the
decisive test for whether county resolution buys anything.

No planner solves: the schedules are read from the Phase 1 plans.npz.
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

from epidemic.paired_tests import battery, state_sign_flip_randomization  # noqa: E402
from epidemic.replay_inputs import (DRAWS, TRIAL_SEED, load_replay,  # noqa: E402
                                    masking_truth, uniform_draws)
from epidemic.state_resolution import simulate_by_state  # noqa: E402

PLANS = ROOT / "outputs/phase1_paired_tests/plans.npz"
OUT = ROOT / "outputs/phase1_clustered"
ARMS = ["epidemic_only", "state_mean", "county_predictor", "exact_county_scores"]
CONTRASTS = [
    ("state_mean", "epidemic_only"),
    ("county_predictor", "epidemic_only"),
    ("exact_county_scores", "epidemic_only"),
    ("county_predictor", "state_mean"),
    ("exact_county_scores", "county_predictor"),
    ("exact_county_scores", "state_mean"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    replay = load_replay(ROOT / "outputs/weekly_case_calibration")
    truth = masking_truth(replay.fips, ROOT / "data/raw")
    stored = np.load(PLANS)
    if not np.array_equal(stored["fips"], replay.fips):
        raise ValueError("stored plans do not match the calibration county order")
    codes, labels = pd.factorize([code[:2] for code in replay.fips])
    groups = len(labels)
    print(f"{len(replay.n)} counties in {groups} state clusters", flush=True)

    per_state = {arm: np.empty((DRAWS, groups)) for arm in ARMS}
    totals = {arm: np.empty(DRAWS) for arm in ARMS}
    for draw, seed in enumerate(range(TRIAL_SEED, TRIAL_SEED + DRAWS)):
        uniforms = uniform_draws(replay, seed)
        for arm in ARMS:
            counts = simulate_by_state(stored[arm], truth, replay, uniforms, codes, groups)
            per_state[arm][draw] = counts
            totals[arm][draw] = counts.sum()
        print(f"draw {draw + 1}/{DRAWS} seed {seed} "
              + " ".join(f"{arm}={totals[arm][draw]:,.0f}" for arm in ARMS), flush=True)

    records = []
    for treatment, control in CONTRASTS:
        label = f"{treatment}_vs_{control}"
        rows = battery(totals[treatment], totals[control], label=label)
        clustered = state_sign_flip_randomization(per_state[treatment], per_state[control],
                                           replicates=10000)
        clustered["contrast"] = label
        clustered["test"] = "state_sign_flip_randomization"
        clustered["total_difference"] = float(
            (per_state[control] - per_state[treatment]).mean(axis=0).sum())
        clustered.pop("null_low", None)
        clustered.pop("null_high", None)
        rows.append(clustered)
        records.extend(rows)
        draw_p = next(r["p_value"] for r in rows if r["test"] == "sign_flip")
        print(f"\n{label}\n  mean difference {clustered['total_difference']:>12,.0f}"
              f"\n  draw-level sign-flip   p = {draw_p:.3g}"
              f"\n  state-level sign-flip  p = {clustered['p_value']:.4f}"
              f"  ({clustered['clusters']} clusters)", flush=True)

    pd.DataFrame(records).to_csv(OUT / "clustered_inference.csv", index=False)
    (OUT / "clustered_inference.json").write_text(json.dumps(records, indent=1))
    frame = pd.DataFrame({arm: totals[arm] for arm in ARMS})
    frame.insert(0, "seed", range(TRIAL_SEED, TRIAL_SEED + DRAWS))
    frame.to_csv(OUT / "trial_totals.csv", index=False)
    np.savez_compressed(OUT / "per_state_infections.npz",
                        states=np.asarray(labels, dtype="U2"),
                        **{arm: per_state[arm] for arm in ARMS})
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
