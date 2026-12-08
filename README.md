# Using County Behavior to Allocate Epidemic Interventions

Yash Agrawal and Sanika Ainchwar · Georgia Institute of Technology

This software replays the fall 2020 COVID-19 wave and compares ways to allocate intervention resources. After extracting the tarball, open `epidemic-responsiveness`. `DOC` contains the [poster](DOC/EPI%20Poster.pdf), [final report](DOC/final-report.pdf), and [LaTeX source](DOC/final-report.tex). `SRC` contains the code, tests, and saved results.

## Setup

1. Install Python 3.11 or newer. Open a terminal in `epidemic-responsiveness/SRC` and run `python -m pip install -e .`.
2. Download the [prepared data ZIP](https://raw.githubusercontent.com/yoshspider/epidemic-responsiveness-optimization/0cf40ad132ac8e4fb0639646e5359b31d1e30ef1/data/replay-inputs.zip) (38.8 MB) and save it as `SRC/data/replay-inputs.zip` without extracting it. If the ZIP is already in place, go straight to the study commands.

## What to run and where to find the results

Run these commands from `SRC`. The CSVs are saved in `SRC/results/final_study/`.

| Command | Results |
| --- | --- |
| `python -m epidemic.final_study` | Three-proxy infection totals (`infection_totals.csv`), paired allocation tests (`allocation_tests.csv`), held-out prediction tests (`prediction_tests.csv`), forecast errors (`state_errors.csv`), and matched-border tests (`border_tests.csv`). |
| `python -m analysis.controlled_allocation_grid` | Infection totals and percent changes for state versus county allocation across the 4×4 grid (`controlled-state-vs-county.csv`). |

## Quick checks

Run `python -m unittest discover -s tests -v` for the software tests. With the data ZIP in place, run `python -m epidemic.final_study --diagnostics-only` for a shorter run that regenerates the replay diagnostics, forecast errors, and border tests.

To restore the earlier validation scripts in the tarball, run `tar -xzf validation-scripts.tar.gz` from `SRC`.
