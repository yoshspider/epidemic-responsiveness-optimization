# Behavioral responsiveness in epidemic resource allocation

Does county-level behavioral information improve the allocation of a fixed
epidemic-intervention budget? A metapopulation SIR over 3,133 US counties
allocates a fixed weekly budget across twelve weeks of autumn 2020, comparing
planners that differ only in what they know about county "responsiveness".

**The answer is no, and the reason is now measured rather than asserted.** What
matters is not behavioral information but **allocation resolution**: 57-63% of
the marginal value of a dose varies *within* states, so a planner constrained
to state-level allocation cannot reach it regardless of what it knows.

This repository holds the code and the tables it writes, nothing else. The
consolidated results record, the pre-registration with its amendments, and the
midterm writeup live with the paper.

| Finding | Size | Status |
|---|---:|---|
| Allocating per county rather than per state | 260,000-515,000 infections | Robust: 10 of 12 specifications, both proxies, p = 1e-04 |
| Knowing every county's true responsiveness | 7,600-377,000 infections | Artifact: significant only under a percentile-rank surface |
| Knowing *predicted* county responsiveness | bounded under ~44,000 | Null in every well-identified specification tested |
| Aggregating the SIR itself to states | 6,350-6,389 infections | Nearly free |

The behavioral path is closed by seven independent obstructions, including two
that no better data would fix: the optimizer consumes a response *slope*, which
no record without intervention dose variation can identify, and the measured
value of responsiveness information turns out to be a function of the proxy
surface's spatial statistics rather than of its epidemiological content.

**Interpretation.** These are internal-validity claims about a model class, not
empirical claims about COVID-19. Assigning survey fractions or mobility indices
as responsiveness is a modeling assumption; the dose has no physical units; and
these simulations do not identify causal effects of spending.

## Layout

| Directory | Contents |
|---|---|
| `epidemic/` | The model: mechanisms, adjoint gradient, optimizer, shared replay inputs, test battery, and three packaged experiments |
| `analysis/` | One script per experiment, each writing one directory under `outputs/`. See [analysis/README.md](analysis/README.md) |
| `outputs/` | Results. The small tables that back every number are versioned; the large `.npz` arrays are not |
| `results/` | The midterm result tables, kept as provenance — their headline is superseded, see below |
| `tests/` | Unit tests for the mechanisms and the state aggregation |
| `data/` | Public inputs, 777 MB, not versioned. Re-fetchable from `data/raw/bootstrap_downloads.json`, which records every source URL with its sha256 |

## Reproduce

Python 3.11 or newer. The first command downloads the public sources and reuses
cached copies.

```bash
python -m pip install -e .
python -m epidemic.data
python -m epidemic.us_weekly_case_calibration
python -m pytest tests/ -q
```

That writes the shared inputs every experiment reads. Then run any script in
`analysis/`, or one of the packaged experiments:

```bash
python analysis/stage3.py
python -m epidemic.paired_tests
python -m epidemic.state_resolution
```

Results in `outputs/` were produced with Python 3.12.11, numpy 2.2.6,
scipy 1.16.2, pandas 2.3.2 and scikit-learn 1.7.2. Stochastic comparisons use
common random numbers from fixed seeds (`TRIAL_SEED = 1049200`, 16 paired
draws), so repeated runs of the same arm are bit-identical; the L-BFGS-B solves
are deterministic given their starts, but the schedule depends on the iteration
budget, which `analysis/item3_convergence.py` quantifies.

## On the midterm headline

The midterm reported a county predictor beating epidemic-only planning by
**1.27%** (`results/summary.csv`). That figure does not
survive scrutiny and the current record supersedes it three ways: it is not
reproducible (cold starts give 1.21%-1.82% depending on the optimizer
configuration), the gain is not distinguishable from a 51-number state lookup
table once inference is clustered on states, and the responsiveness channel it
attributes the gain to is an artifact of an undeclared percentile-rank
transform. `results/` is retained because reproducing and then overturning that
number is part of the result.

## Data sources

Every input is public. `python -m epidemic.data` fetches them and records each
source URL with its sha256 in `data/raw/bootstrap_downloads.json`.

- County COVID-19 reports and the July 2020 masking survey — [NYT data archive](https://github.com/nytimes/covid-19-data)
- County populations — [Census population estimates](https://www.census.gov/programs-surveys/popest/data/data-sets.html)
- Weekly county-to-county flows — [GeoDS mobility data](https://github.com/GeoDS/COVID19USFlows-WeeklyFlows)
- Pre-pandemic county characteristics — [CDC Social Vulnerability Index](https://www.atsdr.cdc.gov/place-health/php/svi/)

[Midterm archive with earlier code, results, and maps](https://github.com/yoshspider/epidemic-responsiveness-optimization/tree/02695ee)
