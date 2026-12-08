# Using County Behavior to Allocate Epidemic Interventions

Yash Agrawal and Sanika Ainchwar · Georgia Institute of Technology

The software replays 12 weeks of the fall 2020 COVID-19 wave. Each county has susceptible, infectious, and recovered populations, and weekly mobility links counties together. The planner distributes a fixed weekly intervention budget. The same dose can reduce transmission by different amounts depending on the assumed county responsiveness.

Extract the tarball and open `epidemic-responsiveness`. `DOC` contains the [poster](DOC/EPI%20Poster.pdf), [final report](DOC/final-report.pdf), and [LaTeX source](DOC/final-report.tex). `SRC` contains the code, software tests, and saved results. Run all commands from `SRC`.

## Install and set up the data

With Python 3.11 or newer, run:

```bash
python -m pip install -e .
```

This one pip command installs the project and its dependencies: NumPy, SciPy, pandas, and scikit-learn.

Download the [prepared data ZIP](https://raw.githubusercontent.com/yoshspider/epidemic-responsiveness-optimization/0cf40ad132ac8e4fb0639646e5359b31d1e30ef1/data/replay-inputs.zip) (38.8 MB) and save it as `SRC/data/replay-inputs.zip`. Leave it zipped. It contains the aligned county inputs, case reports, mobility, and calibration data.

## Run the full study

```bash
python -m epidemic.final_study
```

The main study treats July masking, COVID-19 vaccine non-hesitancy, and Medicare flu uptake as three separate proxies for responsiveness. For each proxy, it compares three planners: one that assumes the same responsiveness everywhere, one that predicts county scores from demographics using ridge regression, and one that receives the exact proxy scores used by the simulator. Paired runs use the same epidemic conditions and random draws so the infection differences reflect the schedules chosen by each planner.

The main study also tests how well demographics predict proxy scores in held-out states, compares statewide and county SIR forecasts against held-out case reports, and checks whether demographically similar counties differ more across state lines than within states. The paired tests measure how consistently one side performed better. The proxies are assumptions about responsiveness in the simulation.

Output files in `SRC/results/final_study/`:

- `infection_totals.csv` — Modeled infection counts by proxy, planner, budget, and transmission setting.
- `allocation_tests.csv` — Paired differences in infections and p-values.
- `prediction_tests.csv` — Held-out proxy prediction errors and tests.
- `state_errors.csv` — State and county SIR forecast errors by jurisdiction.
- `border_tests.csv` — Matched-border comparisons and p-values.

## Compare state and county allocation

```bash
python -m analysis.controlled_allocation_grid
```

The controlled grid crosses four weekly doses with four transmission coefficients. It compares one dose per state against doses that can vary by county. Every schedule is planned and scored in the same county SIR with the same budget and epidemic conditions within each setting. An intermediate plan uses county predictions while keeping one dose per state, which separates the value of finer predictions from the value of finer targeting. Positive percentages mean fewer modeled infections relative to the comparison plan.

Open `SRC/results/final_study/controlled-state-vs-county.csv` for the infection counts and percentage changes.

## Software tests and replay diagnostics

```bash
python -m unittest discover -s tests -v
python -m epidemic.final_study --diagnostics-only
```

The nine software tests check implementation details such as meeting each weekly dose budget, validating the optimizer's calculations, and aggregating counties into states. A passing run ends with `OK`.

The diagnostics command checks the simulator and input alignment and reruns the forecast and border analyses. It writes these files under `results/final_study/`:

- `manifest.json` — Records the replay settings and simulator check. `simulator_parity` should read `passed`. The forecast comparison’s overall errors and unadjusted paired sign-test p-value are recorded under `resolution_test`.
- `state_errors.csv` — Gives the mean absolute daily case-rate error for the statewide and aggregated county SIR forecasts in each of 41 jurisdictions. The forecasts use the same four held-out November weeks. The sign test counts which model has lower error in each jurisdiction.
- `border_matches.csv and border_tests.csv` — Lists the matched counties and summarizes their proxy gaps. Each comparison subtracts the within-state gap from the across-state gap. The signs of the mean differences across 20 state-disjoint borders are tested, with Holm adjustment across the three proxies.

Run `python -m epidemic.final_study` without `--diagnostics-only` to also regenerate the allocation and held-out prediction tests. The controlled 4×4 grid reports deterministic differences in infection totals. Its cells are sensitivity settings.

To restore the older validation scripts from the tarball, run `tar -xzf validation-scripts.tar.gz` from `SRC`.
