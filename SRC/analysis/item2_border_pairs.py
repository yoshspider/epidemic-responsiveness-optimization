"""Item 2: the border-pair natural experiment, and the power calculation the
original Phase 3 was cut down to and never got.

Adjacent counties straddling a state line share geography, climate, labour
market and epidemic timing, but face different state policy regimes. Comparing
within such pairs is the canonical natural experiment in this literature and it
is a far tighter confounding control than the state fixed effects of Stage 1:
state FE compare a county to its own state's mean, while a border pair compares
it to a neighbour 40 km away.

County adjacency needs no new data. The GeoDS flow files carry a centroid for
every county, so a cross-border pair is two counties in different states whose
centroids lie within a distance cutoff. Two cutoffs are reported because the
choice is arbitrary and the result should not depend on it.

Both proxies are tested: July masking, and the mobility indices built in item 1.

What this design can and cannot do. It can test the NECESSARY condition, that a
more cautious county transmits less than its neighbour across the line. It
cannot identify the response SLOPE the optimizer consumes, because neither
county received a dose (Amendment 1). So a null here is decisive against the
proxy and a positive is necessary but not sufficient -- the same asymmetry as
Stage 1, with better confounding control.

The power calculation is reported whatever the point estimate says, because the
original Phase 3 was cut on the claim that a matched design is underpowered by
construction, and that claim should be a number rather than an assertion.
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

from item1_mobility_proxy import DATES, FLOWS, build_indices  # noqa: E402

OUT = ROOT / "outputs/item2_border_pairs"
STAGE1 = ROOT / "outputs/stage01_falsification"
DOSE = 0.10712465128295336
BENCHMARK = 1 - np.exp(-DOSE)
CUTOFFS_KM = [50., 100.]
REPLICATES = 4000
SEED = 20201207
#: 80% power, two-sided 5% test.
POWER_FACTOR = 1.959963985 + 0.841621234


def centroids(fips):
    frame = pd.read_csv(FLOWS / f"{DATES[0]}.csv",
                        usecols=["geoid_o", "lng_o", "lat_o"], dtype={"geoid_o": str})
    frame = frame.drop_duplicates("geoid_o").set_index("geoid_o")
    located = frame.reindex(fips)
    return located.lat_o.to_numpy(float), located.lng_o.to_numpy(float)


def cross_border_pairs(lat, lng, state, cutoff_km, chunk=256):
    """Index pairs (i, j) in different states within cutoff_km, i < j."""
    radians = np.radians(np.stack([lat, lng], axis=1))
    sin_lat, cos_lat = np.sin(radians[:, 0]), np.cos(radians[:, 0])
    left, right = [], []
    for start in range(0, len(lat), chunk):
        stop = min(start + chunk, len(lat))
        block = slice(start, stop)
        cosine = (sin_lat[block, None] * sin_lat[None, :] +
                  cos_lat[block, None] * cos_lat[None, :] *
                  np.cos(radians[block, 1][:, None] - radians[None, :, 1]))
        distance = 6371.0088 * np.arccos(np.clip(cosine, -1, 1))
        rows, cols = np.nonzero(distance <= cutoff_km)
        rows = rows + start
        keep = (rows < cols) & (state[rows] != state[cols])
        left.append(rows[keep])
        right.append(cols[keep])
    return np.concatenate(left), np.concatenate(right)


def paired_slope(dy, dx, weights):
    """Through-the-origin weighted slope; pairs are unordered so there is no
    intercept. Equivalent to including each pair in both orientations."""
    denominator = float(weights @ dx ** 2)
    return float(weights @ (dx * dy) / denominator) if denominator > 0 else np.nan


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(STAGE1 / "transmission_estimates.npz", allow_pickle=True) as saved:
        fips = np.asarray(saved["fips"], dtype=str)
        outcomes = {"theta_production": saved["theta_production"],
                    "theta_no_coupling": saved["theta_no_coupling"],
                    "log_cori_r": np.log(np.where(saved["cori_r"] > 0,
                                                  saved["cori_r"], np.nan))}
        proxies = {"masking_raw": saved["masking_raw"],
                   "masking_rank": saved["masking_rank"]}
        n = saved["population"]
    state = np.asarray([code[:2] for code in fips])
    lat, lng = centroids(fips)
    print(f"{len(fips)} counties, centroids for {int(np.isfinite(lat).sum())}",
          flush=True)

    print("\n=== building mobility indices for the same design ===", flush=True)
    indices = build_indices(fips, n)
    for name, values in indices.items():
        proxies[name] = np.nanmean(values, axis=0)

    records, diagnostics = [], []
    for cutoff in CUTOFFS_KM:
        left, right = cross_border_pairs(lat, lng, state, cutoff)
        # np.minimum has no string loop, so order each pair's labels in Python.
        tags = np.asarray(["-".join(sorted((a, b)))
                           for a, b in zip(state[left], state[right])])
        pair_state, pair_labels = pd.factorize(tags)
        counties_used = len(np.unique(np.concatenate([left, right])))
        print(f"\n=== cutoff {cutoff:.0f} km: {len(left):,} cross-border pairs, "
              f"{counties_used} counties, {len(pair_labels)} state-pair clusters ===",
              flush=True)
        diagnostics.append(dict(cutoff_km=cutoff, pairs=int(len(left)),
                                counties=int(counties_used),
                                state_pair_clusters=int(len(pair_labels))))
        members = [np.flatnonzero(pair_state == group)
                   for group in range(len(pair_labels))]
        rng = np.random.default_rng(SEED)
        picks = rng.integers(0, len(members), size=(REPLICATES, len(members)))
        weight_all = np.minimum(n[left], n[right])
        for outcome_name, outcome in outcomes.items():
            for proxy_name, proxy in proxies.items():
                dy = outcome[left] - outcome[right]
                dx = proxy[left] - proxy[right]
                usable = np.isfinite(dy) & np.isfinite(dx)
                if usable.sum() < 50:
                    continue
                w = weight_all * usable
                point = paired_slope(np.nan_to_num(dy), np.nan_to_num(dx), w)
                draws = np.empty(REPLICATES)
                for replicate in range(REPLICATES):
                    rows = np.concatenate([members[p] for p in picks[replicate]])
                    rows = rows[usable[rows]]
                    draws[replicate] = paired_slope(dy[rows], dx[rows],
                                                    weight_all[rows])
                low, high = np.nanquantile(draws, [.025, .975])
                error = float(np.nanstd(draws, ddof=1))
                spread = float(np.nanpercentile(proxy[np.isfinite(proxy)], 95) -
                               np.nanpercentile(proxy[np.isfinite(proxy)], 5))
                detectable = POWER_FACTOR * error
                records.append(dict(
                    cutoff_km=cutoff, outcome=outcome_name, proxy=proxy_name,
                    pairs=int(usable.sum()), clusters=len(pair_labels),
                    slope=point, ci_low=float(low), ci_high=float(high),
                    cluster_se=error, proxy_spread_p5_p95=spread,
                    implied_pct=float(100 * point * spread),
                    implied_pct_low=float(100 * min(low, high) * spread),
                    implied_pct_high=float(100 * max(low, high) * spread),
                    excludes_zero=bool(low > 0 or high < 0),
                    mdes_slope=float(detectable),
                    mdes_implied_pct=float(100 * detectable * spread),
                    mdes_exceeds_benchmark=bool(detectable * spread > BENCHMARK)))
                row = records[-1]
                print(f"  {outcome_name:18s} ~ {proxy_name:14s} slope "
                      f"{point:+.5f} [{low:+.5f}, {high:+.5f}]  implied "
                      f"{row['implied_pct']:+.2f}%  MDES "
                      f"{row['mdes_implied_pct']:.2f}%  "
                      f"{'SIGNIFICANT' if row['excludes_zero'] else 'null'}",
                      flush=True)
        pd.DataFrame(records).to_csv(OUT / "border_pair_tests.csv", index=False)
        pd.DataFrame(diagnostics).to_csv(OUT / "design_diagnostics.csv", index=False)

    frame = pd.DataFrame(records)
    masking = frame[frame.proxy.str.startswith("masking")]
    mobility = frame[~frame.proxy.str.startswith("masking")]
    any_negative = frame[(frame.slope < 0) & frame.excludes_zero]
    print("\n=== summary ===", flush=True)
    print(f"specifications run: {len(frame)}", flush=True)
    print(f"significant in the expected (negative) direction: {len(any_negative)}",
          flush=True)
    print(f"significant in the wrong direction: "
          f"{int(((frame.slope > 0) & frame.excludes_zero).sum())}", flush=True)
    print(f"\nMDES exceeds the model's {100 * BENCHMARK:.1f}% benchmark in "
          f"{int(frame.mdes_exceeds_benchmark.sum())} of {len(frame)} "
          f"specifications", flush=True)
    print(f"median MDES: {frame.mdes_implied_pct.median():.2f}% of log "
          f"transmission across the proxy's 5th-95th percentile range", flush=True)
    print("\nmasking:  " + ", ".join(
        f"{row.implied_pct:+.1f}%" for _, row in masking.iterrows()), flush=True)
    print("mobility: " + ", ".join(
        f"{row.implied_pct:+.1f}%" for _, row in mobility.iterrows()), flush=True)
    (OUT / "manifest.json").write_text(json.dumps(dict(
        cutoffs_km=CUTOFFS_KM, replicates=REPLICATES,
        outcomes=list(outcomes), proxies=list(proxies),
        benchmark_hazard=float(BENCHMARK),
        specifications=len(frame),
        significant_expected_direction=int(len(any_negative)),
        significant_wrong_direction=int(((frame.slope > 0)
                                         & frame.excludes_zero).sum()),
        mdes_exceeds_benchmark=int(frame.mdes_exceeds_benchmark.sum()),
        median_mdes_implied_pct=float(frame.mdes_implied_pct.median()),
        note="through-the-origin paired slopes, states-pairs resampled as "
             "clusters; identifies a level, not the slope (Amendment 1)",
    ), indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
