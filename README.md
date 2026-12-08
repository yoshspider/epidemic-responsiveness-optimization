# Using County Behavior to Allocate Epidemic Interventions

Yash Agrawal and Sanika Ainchwar · Georgia Institute of Technology

We replay the fall 2020 U.S. COVID-19 wave to compare how county responsiveness information changes intervention allocation.

[Final report](submission/final-report.pdf) · [ACM LaTeX](submission/final-report.tex) · [Saved results](results/final_study/)

## Run the full study

Use Python 3.11 or newer. If you have the separately distributed 1.50 MB archive, extract it and open a terminal in `epidemic-responsiveness/SRC`. If you cloned this repository, run from its root.

```bash
python -m pip install -e .
```

Get the [prepared replay data ZIP](https://raw.githubusercontent.com/yoshspider/epidemic-responsiveness-optimization/0cf40ad132ac8e4fb0639646e5359b31d1e30ef1/data/replay-inputs.zip) (38.8 MB) and save it as `data/replay-inputs.zip` without extracting it. A repository clone already includes this file.

```bash
python -m epidemic.final_study
python -m analysis.controlled_allocation_grid
```

The first command runs the three-proxy allocation study, held-out proxy prediction and forecasting, and matched-border tests. The second runs the controlled 4×4 state-versus-county allocation grid. Both write CSVs under `results/final_study/`.

## Check the installation

```bash
python -m unittest discover -s tests -v
python -m epidemic.final_study --diagnostics-only
```

The second command uses the data ZIP and runs the replay, forecast, and border checks. For run-by-run results, see [allocation tests](results/final_study/allocation_tests.csv), [prediction tests](results/final_study/prediction_tests.csv), [forecast errors](results/final_study/state_errors.csv), [border tests](results/final_study/border_tests.csv), and the [controlled allocation grid](results/final_study/controlled-state-vs-county.csv).

## Software archive

The archive has one `README.txt`, the report and test guide in `DOC`, and the complete source and saved results in `SRC`. The main commands run directly from `SRC`. To restore the earlier validation scripts to their original paths, run `tar -xzf validation-scripts.tar.gz` from `SRC`.

<details>
<summary>View the study heatmaps</summary>

![Three-proxy sensitivity heatmaps](results/final_study/figures/sensitivity.png)

![Improvement with county allocation](submission/figures/county-allocation-improvement.png)

</details>
