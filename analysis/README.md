# Analysis scripts

Each script is one self-contained experiment: it reads `data/` and
`outputs/weekly_case_calibration/`, writes one directory under `outputs/`, and
prints the decision rule it was written to settle. Run any of them from
anywhere:

```
python analysis/stage3.py
```

The repository root is found from the script's own location, so no path
argument is needed; an explicit root may still be passed as the first argument.
Every script validates that the root contains `epidemic/` and exits otherwise.

## Run order

`epidemic/us_weekly_case_calibration.py` must run first — it writes
`outputs/weekly_case_calibration/`, which every other script reads (the weekly
mobility matrices, the initial county state, and the weekly transmission fit).
After that the scripts below are independent of each other except where noted.

| Script | Writes | Settles | Doc section |
|---|---|---|---|
| `clustered_tests.py` | `phase1_clustered` | Whether state clustering changes the Phase 1 verdict | Phase 1 |
| `optimizer_stability.py` | `phase1_optimizer_stability` | Reproducibility of the published 1.27% headline | Optimizer stability |
| `cold_rebaseline.py` | `phase2_cold_baseline` | Cold-start re-baseline of every arm | Phase 1 (redone cold) |
| `dose_variance.py` | `phase3_dose_variance` | What the optimum actually keys on | Phase 3 dose variance |
| `close_inference.py` | `phase3_closed_inference` | Equivalence bounds and the power envelope | Phase 3b |
| `stage01.py` | `stage01_falsification` | Transform ICC (Stage 0) and the masking falsification test (Stage 1) | Stages 0 and 1 |
| `stage2.py` | `stage2_mobility` | Whether the metapopulation coupling is identified, and the arms at four shares | Stage 2 |
| `rmse_difference.py` | `stage2_mobility` | Paired held-out loss bootstrap for Stage 2 Part A (run after `stage2.py`) | Stage 2 |
| `stage3.py` | `stage3_specification` | Specification robustness, 12 cells | Stage 3 |
| `stage4.py` | `stage4_analytic` | Analytic grounding: NGM eigenvector vs adjoint marginal | Stage 4 |
| `item1_mobility_proxy.py` | `item1_mobility_proxy` | Mobility as the proxy: panel falsification and planner substitution | Item 1 |
| `item1_diagnostic.py` | `item1_mobility_proxy` | Whether the mobility surface is a density proxy (run after `item1_mobility_proxy.py`) | Item 1 |
| `item2_border_pairs.py` | `item2_border_pairs` | Border-pair natural experiment and the matched-design MDES | Item 2 |
| `item3_convergence.py` | `item3_convergence` | Whether the action penalty is a solver artifact | Item 3 |
| `multiplicity.py` | `multiplicity` | Whether the significant cells survive correction for the 94 tests reported | Multiplicity |

## Shared helpers

Scripts import helpers from their siblings rather than duplicating them, which
is why they live in one flat directory. Importing a sibling only defines its
functions -- every script guards `main()` behind `__name__ == "__main__"`, so
nothing re-runs.

| Script | Takes from |
|---|---|
| `close_inference.py` | `demean`, `icc` from `stage01.py` |
| `rmse_difference.py` | `build` from `stage2.py` |
| `stage4.py` | the calibration constants, `build_periods`, `refit_weekly` from `stage3.py` |
| `item1_mobility_proxy.py` | the estimators from `stage01.py`; the replay helpers from `stage3.py` |
| `item1_diagnostic.py` | `icc` from `stage01.py`; `build_indices` from `item1_mobility_proxy.py` |
| `item2_border_pairs.py` | `DATES`, `FLOWS`, `build_indices` from `item1_mobility_proxy.py` |
| `item3_convergence.py` | the replay helpers from `stage3.py` |
| `clustered_tests.py`, `cold_rebaseline.py`, `stage2.py` | `simulate_by_state` from `epidemic/state_resolution.py` |

`simulate_by_state` and `state_action_optimize` exist in two deliberately
different versions: the one in `epidemic/state_resolution.py` simulates the
county model and accumulates by state, while `stage3.py` defines its own pair
that act on the coarsened state model. They are **not** redundant -- the Stage 3
and Item 1/3 grids depend on the difference, so do not merge them.

## Entry points that live in `epidemic/` instead

Three experiments are packaged as library modules because other code imports
their functions as well as running them:

| Module | Writes | Settles |
|---|---|---|
| `python -m epidemic.us_weekly_case_calibration` | `weekly_case_calibration` | The shared inputs every other script reads |
| `python -m epidemic.paired_tests` | `phase1_paired_tests` | Phase 1 planners, the test battery, and the scrambled-proxy control |
| `python -m epidemic.state_resolution` | `phase2_state_resolution` | Belief vs action vs model resolution (Phase 2) |

`python -m epidemic.us_case_calibrated_proxy` reproduces the original midterm
experiment whose headline the later phases re-examine; its result tables are in
`results/`.

`multiplicity.py` must run LAST. It reads the inference tables the other
scripts write, so it reflects whatever is currently in `outputs/`; it does not
re-simulate anything.

## Runtime

`stage3.py` is the longest at roughly 30 minutes for 12 cells;
`item3_convergence.py` takes about 40 minutes because it re-solves both arms at
three iteration budgets. Everything else is a few minutes, except
`item1_mobility_proxy.py` and `item2_border_pairs.py`, which each read 688 MB
of raw flow files first. Scripts that write results incrementally
(`stage3.py`, `item1_mobility_proxy.py`, `stage2.py`) leave a usable partial
directory if interrupted. `multiplicity.py` takes about a minute: it only
re-runs sign-flip tests, 22 of them at a million replicates each.
