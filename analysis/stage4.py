"""Stage 4: analytic grounding of the action-resolution result.

The question is *why* coarsening the allocation to 51 state-constant per-capita
levels costs 5.6-7.4% of baseline infections. Three analytic objects are
compared against what the optimizer actually does:

1. The weekly next-generation matrix's dominant-eigenvalue sensitivity,
   sigma_i = u_i v_i / (u.v), which is the first-order reduction in R_eff from
   attenuating county i's incoming hazard. This is the textbook target.
2. The exact first-order marginal from the adjoint gradient at zero dose,
   -dL/dd_iw, and its cost-adjusted form -dL/dd_iw / n_i, which is what a
   greedy planner with one simulation would rank on.
3. The KKT condition the optimizer should satisfy at its own optimum:
   dL/dd_iw = mu_w * n_i for every interior county, since the budget constrains
   sum_i n_i d_iw. Checking it validates the solve and quantifies how much of
   the schedule is interior rather than clipped.

Per the revised plan the responsiveness surface is dropped: beliefs are flat at
REFERENCE in every arm here, because Stage 3 showed the belief channel is an
artifact of the percentile-rank transform. This stage is about hazard geometry.

The decisive quantity for the action penalty is the **between-state share of
the analytic target**. A state-constant per-capita allocation is exactly the
best state-level approximation to the target, so the fraction of target
variance it can reproduce IS the intraclass correlation. A low ICC explains the
penalty mechanically rather than by appeal to simulation output.

At m = 0 the next-generation matrix is diagonal and its dominant eigenvector
degenerates to a unit vector on the single highest-R county, so object 1 is
uninformative there by construction. That is reported, not hidden: it is why
objects 2 and 3 carry the argument at the share Stage 2 could not reject.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import eigs
from scipy.stats import spearmanr

#: The repository root. Defaults to this script's parent directory so the
#: script runs as `python analysis/<name>.py` from anywhere; an explicit path
#: may still be passed as the first argument.
ROOT = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1
        else Path(__file__).resolve().parents[1])
if not (ROOT / "epidemic").is_dir():
    raise SystemExit(f"{ROOT} is not the repository root: no epidemic/ package")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from epidemic.replay_inputs import ITERATIONS, REFERENCE, Replay, planner  # noqa: E402
from epidemic.responsiveness_mechanisms import RECOVERY_PROBABILITY, objective  # noqa: E402
from stage3 import CALIBRATION, DOSE, GAMMA, build_periods, refit_weekly  # noqa: E402

OUT = ROOT / "outputs/stage4_analytic"
CONFIGS = [("production", 0.4314, None),
           ("mid", 0.15, None),
           ("zero_coupling", 0.0, None),
           ("hot_production", 0.4314, 2.0),
           ("hot_zero", 0.0, 2.0)]
BOOTSTRAP = 2000
SEED = 20201207


def weekly_states(replay, weeks):
    """Zero-dose deterministic trajectory, snapshotted at each week's start.

    A planner choosing a schedule before acting has exactly this information,
    so the analytic targets are evaluated here rather than on the trajectory
    the intervention itself produces.
    """
    s, i = replay.s.astype(float).copy(), replay.i.astype(float).copy()
    beta = np.broadcast_to(np.asarray(replay.beta, dtype=float), (weeks,))
    snapshots = []
    for week in range(weeks):
        snapshots.append((s.copy(), i.copy()))
        matrix = replay.matrices[week]
        for _ in range(7):
            prevalence = i / replay.n
            hazard = beta[week] * ((1 - replay.mobility) * prevalence +
                                   replay.mobility * (matrix @ prevalence))
            new = s * -np.expm1(-hazard)
            s -= new
            i += new - RECOVERY_PROBABILITY * i
    return snapshots


def eigen_sensitivity(s, n, matrix, beta, mobility):
    """sigma_i = u_i v_i / (u.v) for the dominant eigenvalue of the weekly NGM.

    K = beta/rho * diag(s) @ ((1-m) I + m M) @ diag(1/n). Returns None when
    m = 0, where K is diagonal and the eigenvector is a unit basis vector.
    """
    if mobility == 0:
        return None, float((beta / RECOVERY_PROBABILITY * s / n).max())
    mixing = (1 - mobility) * sparse.eye(len(n), format="csr") + mobility * matrix
    kernel = (sparse.diags(beta / RECOVERY_PROBABILITY * s) @ mixing
              @ sparse.diags(1 / n)).tocsr()
    start = np.full(len(n), 1 / np.sqrt(len(n)))
    right = eigs(kernel, k=1, which="LM", v0=start, maxiter=20000, tol=1e-10)
    left = eigs(kernel.T.tocsr(), k=1, which="LM", v0=start, maxiter=20000, tol=1e-10)
    value = float(np.real(right[0][0]))
    v = np.abs(np.real(right[1][:, 0]))
    u = np.abs(np.real(left[1][:, 0]))
    product = u * v
    total = product.sum()
    if total <= 0:
        raise ValueError("degenerate eigenvector product")
    return product / total, value


def icc(values, index, groups, weights):
    """Between-state share of weighted variance, with a state cluster bootstrap."""
    def decompose(rows):
        x, w = values[rows], weights[rows]
        g = index[rows]
        mean = np.average(x, weights=w)
        total = np.average((x - mean) ** 2, weights=w)
        between = 0.
        for group in np.unique(g):
            pick = g == group
            share = w[pick].sum() / w.sum()
            between += share * (np.average(x[pick], weights=w[pick]) - mean) ** 2
        return between / total if total > 0 else np.nan

    everything = np.arange(len(values))
    point = decompose(everything)
    members = [np.flatnonzero(index == group) for group in range(groups)]
    members = [m for m in members if len(m) > 0]
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(members), size=(BOOTSTRAP, len(members)))
    draws = np.array([decompose(np.concatenate([members[p] for p in row]))
                      for row in picks])
    low, high = np.nanquantile(draws, [.025, .975])
    return float(point), float(low), float(high)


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
        if not np.array_equal(initial["fips"], fips):
            raise ValueError("county order differs from the stored replay")
        s0, i0 = initial["s"].astype(float), initial["i"].astype(float)
    index, labels = pd.factorize(np.asarray([code[:2] for code in fips]))
    groups = len(labels)
    weeks = len(matrices)
    flat = np.full(len(n), REFERENCE)

    refits = {}
    rows, weekly_rows = [], []
    for name, share, peak in CONFIGS:
        if share not in refits:
            refits[share] = refit_weekly(periods, share, n)
        beta = refits[share].copy()
        if peak is not None:
            beta = beta * (peak * GAMMA / beta.max())
        replay = Replay(n=n, s=s0, i=i0, fips=fips, matrices=matrices,
                        beta=beta, mobility=share)
        print(f"\n=== {name} === m={share} peakR0={beta.max() / GAMMA:.3f}", flush=True)

        snapshots = weekly_states(replay, weeks)
        susceptible_share = float(np.average(snapshots[0][0] / n, weights=n))
        final_share = float(np.average(snapshots[-1][0] / n, weights=n))

        zero = np.zeros((weeks, len(n)))
        loss0, grad0 = objective(zero, n, replay.s, replay.i, flat, matrices,
                                 beta, share, "recipient")
        schedule = planner(replay, ITERATIONS)(flat, (), dose=DOSE)
        loss1, grad1 = objective(schedule, n, replay.s, replay.i, flat, matrices,
                                 beta, share, "recipient")
        print(f"  zero-dose {loss0:,.0f} -> optimized {loss1:,.0f} "
              f"({100 * (loss0 - loss1) / loss0:.3f}%)", flush=True)

        # KKT: dL/dd_iw = mu_w * n_i for interior counties.
        efficiency = -grad1 / n
        interior = (schedule > 1e-6) & (schedule < 8 - 1e-6)
        flat_efficiency = -grad0 / n
        dispersion, flat_dispersion = [], []
        for week in range(weeks):
            pick = interior[week]
            values = efficiency[week][pick]
            dispersion.append(values.std() / abs(values.mean()))
            flat_dispersion.append(flat_efficiency[week].std() /
                                   abs(flat_efficiency[week].mean()))
        print(f"  interior counties {100 * interior.mean():.2f}%  "
              f"KKT CV at optimum {np.mean(dispersion):.4f} "
              f"vs {np.mean(flat_dispersion):.4f} at zero dose", flush=True)

        # Analytic targets per week, correlated against the optimizer's dose.
        greedy, eigen, eigen_capita, eigenvalues = [], [], [], []
        for week in range(weeks):
            s, i = snapshots[week]
            sigma, value = eigen_sensitivity(s, n, matrices[week], beta[week], share)
            eigenvalues.append(value)
            greedy.append(flat_efficiency[week])
            eigen.append(sigma if sigma is not None else np.full(len(n), np.nan))
            eigen_capita.append(sigma / n if sigma is not None else np.full(len(n), np.nan))
        greedy = np.asarray(greedy)
        eigen, eigen_capita = np.asarray(eigen), np.asarray(eigen_capita)
        hazard = np.asarray([beta[w] * snapshots[w][1] / n for w in range(weeks)])

        for week in range(weeks):
            record = dict(config=name, mobility=share, peak_r0=peak, week=week,
                          dominant_eigenvalue=eigenvalues[week],
                          kkt_cv=dispersion[week], kkt_cv_zero=flat_dispersion[week],
                          interior_share=float(interior[week].mean()))
            for label, target in (("greedy", greedy[week]), ("eigen", eigen[week]),
                                  ("eigen_per_capita", eigen_capita[week]),
                                  ("hazard", hazard[week])):
                if np.isfinite(target).all():
                    record[f"spearman_{label}"] = float(
                        spearmanr(schedule[week], target).statistic)
                else:
                    record[f"spearman_{label}"] = np.nan
            weekly_rows.append(record)

        pooled = {}
        for label, target in (("greedy", greedy), ("eigen", eigen),
                              ("eigen_per_capita", eigen_capita), ("hazard", hazard)):
            if np.isfinite(target).all():
                pooled[label] = float(spearmanr(schedule.ravel(), target.ravel()).statistic)
            else:
                pooled[label] = np.nan
        print("  spearman(dose, target): " + "  ".join(
            f"{k} {v:+.3f}" if np.isfinite(v) else f"{k} n/a" for k, v in pooled.items()),
            flush=True)

        # The action penalty, explained: the between-state share of the target.
        mean_greedy = greedy.mean(axis=0)
        mean_dose = schedule.mean(axis=0)
        target_icc = icc(mean_greedy, index, groups, n)
        dose_icc = icc(mean_dose, index, groups, n)
        if np.isfinite(eigen).all():
            eigen_icc = icc(eigen_capita.mean(axis=0), index, groups, n)
        else:
            eigen_icc = (np.nan, np.nan, np.nan)
        print(f"  ICC greedy target {target_icc[0]:.3f} "
              f"[{target_icc[1]:.3f}, {target_icc[2]:.3f}]   "
              f"dose {dose_icc[0]:.3f} [{dose_icc[1]:.3f}, {dose_icc[2]:.3f}]", flush=True)

        rows.append(dict(
            config=name, mobility=share, peak_r0=peak,
            peak_r0_actual=float(beta.max() / GAMMA),
            susceptible_share_start=susceptible_share,
            susceptible_share_end=final_share,
            zero_dose_infections=float(loss0), optimized_infections=float(loss1),
            gain_pct=float(100 * (loss0 - loss1) / loss0),
            interior_share=float(interior.mean()),
            kkt_cv_optimum=float(np.mean(dispersion)),
            kkt_cv_zero_dose=float(np.mean(flat_dispersion)),
            dominant_eigenvalue_mean=float(np.mean(eigenvalues)),
            spearman_greedy=pooled["greedy"], spearman_eigen=pooled["eigen"],
            spearman_eigen_per_capita=pooled["eigen_per_capita"],
            spearman_hazard=pooled["hazard"],
            icc_target=target_icc[0], icc_target_low=target_icc[1],
            icc_target_high=target_icc[2],
            icc_dose=dose_icc[0], icc_dose_low=dose_icc[1], icc_dose_high=dose_icc[2],
            icc_eigen_per_capita=eigen_icc[0]))
        pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
        pd.DataFrame(weekly_rows).to_csv(OUT / "weekly.csv", index=False)

    frame = pd.DataFrame(rows)
    print("\n" + frame[["config", "peak_r0_actual", "spearman_greedy", "spearman_eigen",
                        "spearman_eigen_per_capita", "spearman_hazard", "icc_target",
                        "icc_dose", "kkt_cv_optimum"]].to_string(
        index=False, float_format=lambda v: f"{v:.3f}"), flush=True)
    (OUT / "manifest.json").write_text(json.dumps(dict(
        configs=[dict(name=c[0], mobility=c[1], peak_r0=c[2]) for c in CONFIGS],
        dose=DOSE, iterations=ITERATIONS, belief="flat at REFERENCE",
        bootstrap_replicates=BOOTSTRAP, weeks=weeks, counties=len(n), states=groups,
        note="targets evaluated on the zero-dose trajectory; NGM eigen-analysis "
             "is degenerate at m=0 by construction and reported as n/a",
    ), indent=2))
    print(f"\nwrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
