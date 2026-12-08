# Using County Behavior to Allocate Epidemic Interventions

Yash Agrawal and Sanika Ainchwar · Georgia Institute of Technology

Start by extracting `epidemic-responsiveness-software.tar.gz`. The extracted `epidemic-responsiveness` folder contains one `README.txt` and two directories.

- `DOC/` contains the [poster](DOC/EPI%20Poster.pdf), [final report](DOC/final-report.pdf), [editable LaTeX](DOC/final-report.tex), figures, and the [test and results guide](DOC/tests-and-results.md).
- `SRC/` contains all study code, software tests, and saved results.

## Install and run the full study

1. Install Python 3.11 or later. Open a terminal in `epidemic-responsiveness/SRC` and run `python -m pip install -e .`.
2. Download the [prepared input data](https://raw.githubusercontent.com/yoshspider/epidemic-responsiveness-optimization/0cf40ad132ac8e4fb0639646e5359b31d1e30ef1/data/replay-inputs.zip) (38.8 MB) and save it as `SRC/data/replay-inputs.zip`. Keep it as a ZIP. Create the `data` folder under `SRC` if needed.
3. From `SRC`, run both commands:

   ```bash
   python -m epidemic.final_study
   python -m analysis.controlled_allocation_grid
   ```

The first command runs the three-proxy study, held-out prediction and forecasting, and the matched-border tests. The second reruns the controlled state-versus-county allocation comparison. Both write to `SRC/results/final_study/`.

## Quick checks

From `SRC`, run `python -m unittest discover -s tests -v` for the software tests. With the data ZIP in place, run `python -m epidemic.final_study --diagnostics-only` for the replay, forecast, and border checks. The [test guide](DOC/tests-and-results.md) explains the methods and points to the saved outputs.

The archive's earlier validation scripts can be restored with `tar -xzf validation-scripts.tar.gz` from `SRC`. The full study commands do not require that step.

<details>
<summary>View the study heatmaps</summary>

![Three-proxy sensitivity heatmaps](DOC/figures/sensitivity.png)

![Improvement with county allocation](DOC/figures/county-allocation-improvement.png)

</details>

