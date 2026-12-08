"""Is the county-predictor advantage stable to the optimizer's own settings?

The published run reports 1.27% and the Phase 1 re-run reports 1.45% from the
same pipeline, the same data, and two brentq doses that differ by 1.5e-6. This
sweep isolates the cause by re-solving the predictor arm under the two doses,
three iteration budgets, and warm versus cold starts, evaluating every
configuration on the same sixteen common-random-number draws.

If the spread across configurations is comparable to the effect itself, the
headline is not stable to two significant figures and must be reported as a
range with the optimizer's contribution stated.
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

from epidemic.replay_inputs import (DRAWS, REFERENCE, TRIAL_SEED,  # noqa: E402
                                    load_replay, masking_truth, planner, predict,
                                    simulate, svi_features, uniform_draws)

OUT = ROOT / "outputs/phase1_optimizer_stability"
DOSES = {"cached": 0.10712465128295336, "published": 0.1071261202214689}
CONFIGS = [
    ("cached", 60, "warm"),
    ("published", 60, "warm"),
    ("cached", 30, "warm"),
    ("cached", 120, "warm"),
    ("cached", 60, "cold"),
    ("published", 60, "cold"),
]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    replay = load_replay(ROOT / "outputs/weekly_case_calibration")
    truth = masking_truth(replay.fips, ROOT / "data/raw")
    features = svi_features(replay.fips, replay.n, ROOT / "data/raw")
    predicted = predict(truth, features, replay.states)
    print(f"predictor built: mean {predicted.mean():.4f} sd {predicted.std():.4f} "
          f"corr with truth {np.corrcoef(predicted, truth)[0, 1]:.4f}", flush=True)

    uniforms = [uniform_draws(replay, seed)
                for seed in range(TRIAL_SEED, TRIAL_SEED + DRAWS)]
    reference = np.full(len(replay.n), REFERENCE)
    baselines, schedules, records = {}, {}, []

    def evaluate(schedule):
        return np.array([simulate(schedule, truth, replay, u) for u in uniforms], dtype=float)

    for dose_name, iterations, start_mode in CONFIGS:
        dose = DOSES[dose_name]
        key = (dose_name, iterations)
        plan = planner(replay, iterations)
        if key not in baselines:
            print(f"\nsolving epidemic_only dose={dose_name} iters={iterations}", flush=True)
            schedule = plan(reference, dose=dose)
            baselines[key] = (schedule, evaluate(schedule))
            print(f"  epidemic_only mean {baselines[key][1].mean():,.0f}", flush=True)
        base_schedule, base_totals = baselines[key]
        starts = [base_schedule] if start_mode == "warm" else []
        tag = f"{dose_name}_{iterations}_{start_mode}"
        print(f"solving county_predictor {tag}", flush=True)
        schedule = plan(predicted, starts, dose=dose)
        totals = evaluate(schedule)
        schedules[tag] = schedule
        diff = base_totals - totals
        gain = 100 * (1 - totals.mean() / base_totals.mean())
        records.append(dict(dose=dose_name, dose_value=dose, iterations=iterations,
                            start=start_mode, epidemic_only=float(base_totals.mean()),
                            county_predictor=float(totals.mean()),
                            mean_difference=float(diff.mean()),
                            sd_difference=float(diff.std(ddof=1)),
                            gain_pct=float(gain)))
        print(f"  county_predictor mean {totals.mean():,.0f}  gain {gain:.3f}%", flush=True)

    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "optimizer_stability.csv", index=False)
    tags = list(schedules)
    distance = pd.DataFrame(
        [[float(np.abs(schedules[a] - schedules[b]).sum() / (dose_total := np.abs(
            schedules[a]).sum())) for b in tags] for a in tags], index=tags, columns=tags)
    distance.to_csv(OUT / "schedule_distance.csv")
    np.savez_compressed(OUT / "predictor_schedules.npz",
                        fips=replay.fips, predicted=predicted, **schedules)
    spread = frame.gain_pct.max() - frame.gain_pct.min()
    (OUT / "manifest.json").write_text(json.dumps(dict(
        configurations=records, paired_draws=DRAWS,
        gain_pct_min=float(frame.gain_pct.min()), gain_pct_max=float(frame.gain_pct.max()),
        gain_pct_spread=float(spread), published_gain_pct=1.26791457618749,
    ), indent=2))
    print("\n" + frame[["dose", "iterations", "start", "epidemic_only",
                        "county_predictor", "gain_pct"]].to_string(index=False), flush=True)
    print(f"\ngain spread across configurations: {spread:.3f} percentage points", flush=True)
    print("relative L1 distance between predictor schedules:", flush=True)
    print(distance.round(4).to_string(), flush=True)
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
