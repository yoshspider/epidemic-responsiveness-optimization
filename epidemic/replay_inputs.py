"""Shared replay state, response surfaces, planner factory, and budget cache.

Every experiment in this project must read the same twelve-week replay state and
the same assumed response surface as the published main result. Keeping those
loaders in one module guarantees that a control experiment is compared against
the main result itself rather than against a slightly different reconstruction
of it, and that the weekly budget is identical across arms.

The budget search (``budget_for_target``) is the single most expensive step that
is also perfectly deterministic: it costs one planner solve per bisection step
and always returns the same answer for the same inputs. It is therefore cached
on disk, keyed by every input that can change its value.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import brentq
from scipy.stats import binom, rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .responsiveness_mechanisms import RECOVERY_PROBABILITY, force, objective, optimize

CALIBRATION = Path("outputs/weekly_case_calibration")
RAW = Path("data/raw")
DOSE_CACHE = Path("outputs/dose_cache.json")
DOSE = 0.8
REFERENCE = 0.5
DRAWS = 16
ITERATIONS = 60
TRIAL_SEED = 1049200

SVI_COLUMNS = [
    "E_PCI",
    "EP_POV",
    "EP_UNEMP",
    "EP_NOHSDP",
    "EP_AGE65",
    "EP_DISABL",
    "EP_SNGPNT",
    "EP_LIMENG",
    "EP_NOVEH",
    "EP_UNINSUR",
    "AREA_SQMI",
]


@dataclass
class Replay:
    """The fitted twelve-week county replay: state, mobility, and transmission."""

    n: np.ndarray
    s: np.ndarray
    i: np.ndarray
    fips: np.ndarray
    matrices: list
    beta: np.ndarray
    mobility: float

    @property
    def weeks(self):
        return len(self.matrices)

    @property
    def states(self):
        return [code[:2] for code in self.fips]


def load_replay(calibration=CALIBRATION):
    """Read the calibration outputs written by ``us_weekly_case_calibration``."""
    calibration = Path(calibration)
    fitted = pd.read_csv(calibration / "weekly_tracking_fit.csv")
    beta, mobility = fitted.beta.to_numpy(), float(fitted.mobility_share.iloc[0])
    with np.load(calibration / "initial_replay.npz") as initial:
        n, s, i, fips = (initial[key] for key in ("n", "s", "i", "fips"))
    matrices = [
        sparse.load_npz(calibration / f"mobility_{week}.npz") for week in range(len(fitted))
    ]
    return Replay(n=n, s=s, i=i, fips=fips, matrices=matrices, beta=beta, mobility=mobility)


def masking_truth(fips, raw=RAW):
    """Percentile ranks of July 2020 NYT masking, used as assumed responsiveness."""
    mask = pd.read_csv(Path(raw) / "nyt_mask_use.csv", dtype={"COUNTYFP": str}).set_index(
        "COUNTYFP"
    )
    july = (mask.ALWAYS + mask.FREQUENTLY + 0.5 * mask.SOMETIMES).reindex(fips).to_numpy()
    if not np.isfinite(july).all():
        raise ValueError("NYT masking is missing for a calibration county")
    return (rankdata(july) - 0.5) / len(july)


def svi_features(fips, n, raw=RAW):
    """Demographic predictors for the county responsiveness model."""
    svi = pd.read_csv(
        Path(raw) / "alternative_sources/cdc_svi2018_counties.csv", dtype={"FIPS": str}
    )
    features = (
        svi.set_index("FIPS")[SVI_COLUMNS].reindex(fips).apply(pd.to_numeric, errors="coerce")
    )
    features = features.where(features >= 0)
    features["log_population"] = np.log(n)
    features["log_density"] = np.log1p(n / features.pop("AREA_SQMI").replace(0, np.nan))
    return features


def predict(target, features, states):
    """Predict each state using labeled counties in other states only."""
    features = features.to_numpy()
    observed = np.isfinite(target)
    prediction = np.empty(len(target))
    for train, test in GroupKFold(5).split(features, groups=states):
        train = train[observed[train]]
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
        prediction[test] = model.fit(features[train], target[train]).predict(features[test])
    return np.clip(prediction, 0, 1)


def planner(replay, iterations=ITERATIONS, mechanism="recipient"):
    """Return ``plan(response, starts, dose)`` for this replay's fixed geography."""

    def plan(response, starts=(), *, dose=DOSE):
        return optimize(
            replay.n,
            replay.s,
            replay.i,
            response,
            replay.matrices,
            replay.beta,
            replay.mobility,
            mechanism,
            dose,
            starts,
            iterations,
            schedule="weekly",
        )[0]

    return plan


def _cache_key(target, reference, iterations, counties, dose_ceiling, xtol):
    """Numeric types are normalized so 3500000 and 3500000.0 are the same key.

    Without this, passing the target as an int and as a float produces two
    different JSON keys for the same question and silently re-runs the eight
    planner solves the cache exists to avoid.
    """
    return json.dumps(
        dict(
            target=float(target),
            reference=float(reference),
            iterations=int(iterations),
            counties=int(counties),
            dose_ceiling=float(dose_ceiling),
            xtol=float(xtol),
        ),
        sort_keys=True,
    )


def budget_for_target(
    replay,
    truth,
    target,
    *,
    reference=REFERENCE,
    iterations=ITERATIONS,
    dose_ceiling=DOSE,
    xtol=0.0005,
    maxiter=200,
    cache=DOSE_CACHE,
    verbose=True,
):
    """Find the weekly dose whose epidemic-only plan reaches ``target`` infections.

    Deterministic given its inputs, so the answer is cached on disk. Every input
    that can move the answer is part of the cache key; a changed calibration
    changes the county count, and a changed iteration budget changes the plans.
    """
    if not np.isfinite(target) or target <= 0:
        raise ValueError("target must be positive and finite")
    key = _cache_key(target, reference, iterations, len(replay.n), dose_ceiling, xtol)
    cache = Path(cache) if cache is not None else None
    if cache is not None and cache.exists():
        stored = json.loads(cache.read_text())
        if key in stored:
            if verbose:
                print(f"Dose {stored[key]:.5f} read from {cache}", flush=True)
            return float(stored[key])
    plan = planner(replay, iterations)
    flat = np.full(len(replay.n), reference)

    def gap(budget):
        schedule = plan(flat, dose=budget) if budget else np.zeros((replay.weeks, len(replay.n)))
        infections = objective(
            schedule,
            replay.n,
            replay.s,
            replay.i,
            truth,
            replay.matrices,
            replay.beta,
            replay.mobility,
            "recipient",
            gradient=False,
        )
        if verbose:
            print(
                f"Dose {budget:.5f}: epidemic-only mean-count total {infections:,.0f}", flush=True
            )
        return infections - target

    dose = float(brentq(gap, 0, dose_ceiling, xtol=xtol, maxiter=maxiter))
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        stored = json.loads(cache.read_text()) if cache.exists() else {}
        stored[key] = dose
        cache.write_text(json.dumps(stored, indent=2, sort_keys=True))
    return dose


def uniform_draws(replay, seed):
    """Common random numbers: one inverse-CDF draw per county-day and transition."""
    uniforms = np.random.default_rng(seed).random((7 * replay.weeks, 2, len(replay.n)))
    return np.maximum(uniforms, np.finfo(float).tiny)


def simulate(schedule, truth, replay, uniforms):
    """One stochastic realization of the replay under a weekly allocation."""
    s, i = replay.s.astype(np.int64), replay.i.astype(np.int64)
    initial = s.sum()
    weekly_beta = np.broadcast_to(np.asarray(replay.beta, dtype=float), (replay.weeks,))
    for day, (u_new, u_recovered) in enumerate(uniforms):
        week = day // 7
        h = force(
            i,
            replay.n,
            truth,
            schedule[week],
            replay.matrices[week],
            weekly_beta[week],
            replay.mobility,
            "recipient",
        )
        new = binom.ppf(u_new, s, -np.expm1(-h)).astype(np.int64)
        recovered = binom.ppf(u_recovered, i, RECOVERY_PROBABILITY).astype(np.int64)
        s -= new
        i += new - recovered
    return int(initial - s.sum())


def state_mean_response(truth, n, fips):
    """Replace each county's score with its population-weighted state mean.

    This is the strongest planner that uses no within-state information. The
    gap between it and the oracle is the part of the oracle's advantage that a
    county-resolution signal is required to capture; anything a state-level
    covariate could supply is already inside this arm.
    """
    index = pd.factorize(np.asarray([code[:2] for code in fips]))[0]
    numerator = np.bincount(index, weights=np.asarray(truth) * n)
    denominator = np.bincount(index, weights=n)
    return (numerator / denominator)[index]


def scramble(truth, seed, alignment=0.0):
    """Permute a fraction ``1 - alignment`` of the response scores among themselves.

    The marginal distribution of scores is preserved exactly, so the planner
    faces the same heterogeneity and the same budget geometry; only the mapping
    from score to county is destroyed. ``alignment=1`` returns the truth and
    ``alignment=0`` destroys all county-level information.
    """
    rng = np.random.default_rng(seed)
    scores = np.asarray(truth, dtype=float).copy()
    count = round((1 - alignment) * len(scores))
    if count < 2:
        return scores
    index = rng.permutation(len(scores))[:count]
    scores[index] = scores[index][rng.permutation(count)]
    return scores
