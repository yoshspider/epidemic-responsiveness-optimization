"""Re-solve all four Phase 1 arms from cold starts and re-run every test.

Phase 1 warm-started each informed arm from the epidemic-only schedule. The
optimizer sweep showed that handicaps the predictor by 0.6 percentage points,
and it should handicap an arm in proportion to how far its optimum sits from
the baseline schedule -- which means it penalizes the information-rich arms
most and compresses the gaps between them. Every Phase 1 contrast therefore
has to be re-measured without warm starts before any of it can be believed.

Infections are accumulated by state so the draw-level and state-clustered
tests both come out of the same simulation pass.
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
from epidemic.replay_inputs import (DRAWS, ITERATIONS, REFERENCE,  # noqa: E402
                                    TRIAL_SEED, budget_for_target, load_replay,
                                    masking_truth, planner, predict,
                                    state_mean_response, svi_features, uniform_draws)
from epidemic.state_resolution import simulate_by_state  # noqa: E402

OUT = ROOT / "outputs/phase2_cold_baseline"
TARGET = 3500000.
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
    features = svi_features(replay.fips, replay.n, ROOT / "data/raw")
    predicted = predict(truth, features, replay.states)
    print(f"predictor r={np.corrcoef(predicted, truth)[0, 1]:.4f} "
          f"sd={predicted.std():.4f} truth sd={truth.std():.4f}", flush=True)

    dose = budget_for_target(replay, truth, TARGET,
                             cache=ROOT / "outputs/dose_cache.json")
    print(f"dose {dose:.11f}", flush=True)
    plan = planner(replay, ITERATIONS)
    responses = {
        "epidemic_only": np.full(len(replay.n), REFERENCE),
        "state_mean": state_mean_response(truth, replay.n, replay.fips),
        "county_predictor": predicted,
        "exact_county_scores": truth,
    }
    schedules = {}
    for arm in ARMS:
        print(f"solving {arm} cold", flush=True)
        schedules[arm] = plan(responses[arm], (), dose=dose)
        np.testing.assert_allclose(schedules[arm] @ replay.n, dose * replay.n.sum(),
                                   rtol=1e-8)

    codes, labels = pd.factorize(np.asarray([code[:2] for code in replay.fips]))
    groups = len(labels)
    per_state = {arm: np.empty((DRAWS, groups)) for arm in ARMS}
    totals = {arm: np.empty(DRAWS) for arm in ARMS}
    for draw, seed in enumerate(range(TRIAL_SEED, TRIAL_SEED + DRAWS)):
        uniforms = uniform_draws(replay, seed)
        for arm in ARMS:
            counts = simulate_by_state(schedules[arm], truth, replay, uniforms, codes, groups)
            per_state[arm][draw] = counts
            totals[arm][draw] = counts.sum()
        print(f"draw {draw + 1}/{DRAWS} "
              + " ".join(f"{a}={totals[a][draw]:,.0f}" for a in ARMS), flush=True)

    base = totals["epidemic_only"].mean()
    oracle_gap = base - totals["exact_county_scores"].mean()
    summary = []
    for arm in ARMS:
        gain = base - totals[arm].mean()
        summary.append(dict(policy=arm, mean_infections=float(totals[arm].mean()),
                            gain=float(gain), gain_pct=float(100 * gain / base),
                            share_of_oracle_pct=float(100 * gain / oracle_gap)))
    frame = pd.DataFrame(summary)
    frame.to_csv(OUT / "summary.csv", index=False)

    records = []
    for treatment, control in CONTRASTS:
        label = f"{treatment}_vs_{control}"
        rows = battery(totals[treatment], totals[control], label=label)
        clustered = state_sign_flip_randomization(per_state[treatment], per_state[control],
                                           replicates=10000)
        clustered.update(contrast=label, test="state_sign_flip_randomization",
                         total_difference=float(
                             (per_state[control] - per_state[treatment]).mean(axis=0).sum()))
        clustered.pop("null_low", None)
        clustered.pop("null_high", None)
        rows.append(clustered)
        records.extend(rows)
        draw_p = next(r["p_value"] for r in rows if r["test"] == "sign_flip")
        print(f"{label:46s} diff {clustered['total_difference']:>10,.0f}"
              f"  draw p={draw_p:.3g}  state p={clustered['p_value']:.4f}", flush=True)

    pd.DataFrame(records).to_csv(OUT / "cold_inference.csv", index=False)
    (OUT / "cold_inference.json").write_text(json.dumps(records, indent=1))
    trials = pd.DataFrame({a: totals[a] for a in ARMS})
    trials.insert(0, "seed", range(TRIAL_SEED, TRIAL_SEED + DRAWS))
    trials.to_csv(OUT / "trials.csv", index=False)
    np.savez_compressed(OUT / "plans.npz", fips=replay.fips, predicted=predicted,
                        **schedules)
    np.savez_compressed(OUT / "per_state_infections.npz",
                        states=np.asarray(labels, dtype="U2"),
                        **{a: per_state[a] for a in ARMS})
    (OUT / "manifest.json").write_text(json.dumps(dict(
        counties=len(replay.n), clusters=groups, weekly_dose=dose,
        target_baseline=TARGET, iterations=ITERATIONS, starts="cold (none)",
        paired_draws=DRAWS, oracle_gap=float(oracle_gap),
        predictor_correlation=float(np.corrcoef(predicted, truth)[0, 1]),
    ), indent=2))
    print("\n" + frame.to_string(index=False), flush=True)
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
