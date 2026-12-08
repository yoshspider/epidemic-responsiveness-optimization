# Using County Behavior to Allocate Epidemic Interventions

Yash Agrawal and Sanika Ainchwar · Georgia Institute of Technology

Consider an agency with a fixed weekly budget to promote protective behavior across U.S. counties. The agency must decide how to distribute its resources to minimize COVID-19 transmission. Intervention effectiveness depends on county population and responsiveness to interventions. We assume spending reduces transmission with diminishing returns, so the same investment may have different effects across counties.

We use a county-level susceptible, infectious, and recovered (SIR) model to replay September 7 through November 29, 2020. Counties are connected through weekly mobility networks. We ask how much knowing county responsiveness improves intervention allocation, and how much of that improvement we can recover when responsiveness is estimated from available county data.

[Final report (PDF)](submission/final-report.pdf) · [Editable ACM LaTeX source](submission/final-report.tex) · [Prepared replay data](data/replay-inputs.zip) · [All allocation tests](results/final_study/allocation_tests.csv)

## How the comparison works

| Planner | What it knows when assigning doses |
| --- | --- |
| Epidemic only | Assumes every county has the same responsiveness score of 0.5. It can still assign different doses based on the outbreak and mobility. |
| Demographic predictor | Uses ridge regression to predict each county's proxy rank from population, density, and socioeconomic characteristics. Entire states are held out during training. |
| Exact scores | Receives the same county responsiveness scores used by the simulator. This gives a benchmark for what better information is worth under that assumption. |

A dose is the amount of intervention effort per resident. Every planner spends the same population-weighted budget each week. Each proxy defines its own set of county responsiveness scores, and we compare plans within that set under the same initial conditions, mobility, transmission rates, and random draws.

## Reported cases and modeled infections

The historical calibration used 6,995,303 reported cases on eligible county-days. The fitted replay with no added intervention produced 7,027,919 modeled infections across all modeled county-days. Weekly case and proxy counts are available in the [data table](results/final_study/weekly_proxy_infections.csv).

### How much did better information help?

| Assumed response proxy | Epidemic-only infections | Demographic planner infections | Exact-score planner infections |
| --- | ---: | ---: | ---: |
| July masking | 2,301,197 | 2,258,747 (1.84% fewer) | 2,168,269 (5.78% fewer) |
| COVID-19 vaccine non-hesitancy | 2,558,098 | 2,528,287 (1.17% fewer) | 2,438,983 (4.66% fewer) |
| Medicare flu vaccination uptake | 2,417,929 | 2,372,545 (1.88% fewer) | 2,268,185 (6.19% fewer) |

The table shows means across the same 16 seeds at calibrated transmission and weekly dose 0.2. Each percentage compares a planner with the epidemic-only planner in the same row. The demographic planner recovered about 25% to 32% of the modeled gains from exact scores. All six improvements held across all 16 matched runs (Holm-adjusted p = 0.00519). [Infection totals for every setting](results/final_study/infection_totals.csv) · [Individual simulation runs](results/final_study/allocation_trials.csv)

We also crossed weekly doses and daily transmission coefficients of **0.2, 0.4, 0.6, and 0.8**. Exact scores improved on epidemic-only planning for all 48 proxy and setting combinations. The demographic planner improved in 45. The three losses occurred with the flu uptake proxy at transmission 0.6. For example, at dose 0.6, that planner produced 3.47% more modeled infections, while the exact-score planner produced 9.41% fewer.

![Three-proxy heatmaps showing the percent change in modeled infections across weekly doses and transmission rates. Blue means fewer infections and red means more compared with epidemic-only planning.](results/final_study/figures/sensitivity.png)

### State versus county

**Held-out forecasts.** We fit transmission on the first eight weeks and evaluated four one-week forecasts in November. One model simulates counties and adds up predictions by state. The other simulates each state as one unit. The graph subtracts the county model's error from the statewide model's error. Dots to the right of zero favor the county model. Errors averaged **20.81** for statewide SIR and **20.78** for the county SIR, in cases per 100,000 people per day (41 jurisdictions, p = 0.755). [Forecast errors by state](results/final_study/state_errors.csv)

![Differences in held-out forecast error between statewide and county SIR](submission/figures/state-resolution.png)

**Allocation.** We use the county SIR to choose and evaluate all three schedules. All plans start with the same epidemic, spend the same weekly budget, and are scored with the same county masking response scores.

| Plan | Predictions used to choose doses | Doses allowed |
| --- | --- | --- |
| State | Population-weighted state averages of county predictions | One dose per resident for each state per week |
| State with county information | County predictions | One dose per resident for each state per week |
| County | County predictions | One dose per resident for each county per week |

#### Improvement with county allocation

Percent fewer modeled infections than the statewide plan using state-average predictions.

<img src="submission/figures/county-allocation-improvement.png" width="460" alt="Improvement with county allocation across sixteen transmission and dose settings. All cells are positive, ranging from 0.04% to 16.23%.">

At transmission **0.2** and dose **0.8**, the three plans projected **2,347,651**, **2,307,121**, and **1,966,663** infections in the order shown above. The county plan reduced infections by **380,988** relative to the state plan. At that setting, using county predictions while keeping one dose per state reduced infections by **1.73%**. Allowing separate county doses then reduced infections by another **14.76%** relative to that intermediate plan. The infection totals for every plan decreased as doses increased and increased as transmission rose.

This grid compares fixed settings in a deterministic masking replay. The county optimizer hit the 120-iteration limit in all 16 settings. The smallest differences are close to ties. [Infection totals and both supporting comparisons for all 16 settings](results/final_study/controlled-state-vs-county.csv)

### Across-state versus within-state gaps

![Matched county gaps across state borders and within the same state](results/final_study/figures/border-matches.png)

Each matched set contains an anchor county and two demographically similar neighbors. One neighbor is across the state line, and the other is in the anchor's state. We measure how far each neighbor's proxy score is from the anchor's score. For one masking match, those gaps were **4.65 percentage points across the state line** and **6.70 within the same state**. The across-state gap minus the within-state gap was **−2.05 percentage points**.

The left panel shows the median of each type of gap across 89 matched sets. For the right panel, we subtract the gaps for each set and average the differences within each of 20 state borders. The right-hand bars show the median of those 20 border averages. The test counts how many borders have larger gaps across state lines. HHS vaccine non-hesitancy had the clearest border pattern (adjusted p = 0.00121). HHS uses state of residence in its estimates, so the gap may partly reflect how that measure was built. [Matched counties](results/final_study/border_matches.csv) · [Border tests](results/final_study/border_tests.csv)

## What we can conclude about the proxies

Masking, vaccine attitudes, and flu uptake describe how people behave or what they report. Responsiveness is how much an **additional** intervention changes behavior or transmission. The simulation uses each proxy's ranks as an assumed response. The comparison shows what that information can buy under that assumption. Measuring the real response to more spending would require observing how behavior or transmission changes under different intervention doses.

Additional checks found that the apparent benefit depended on how masking was scaled and what the county predictor was compared against. For example, with raw masking fractions and no mobility coupling, exact county scores added little over state-average scores. In a cold-start comparison, the demographic planner saved about **5,489 modeled infections** relative to a planner that used state-average response scores and could still vary doses by county. Its 90% state-cluster interval ranged from about **32,174 more infections to 42,656 fewer**. Across these checks, the benefit from being able to assign different doses within a state was more consistent than the benefit from finer response estimates. [Scale checks](outputs/stage01_falsification/stage0_transform_icc.csv) · [Specification comparisons](outputs/stage3_specification/inference.csv) · [State-clustered intervals](outputs/phase3_closed_inference/equivalence.csv)

## Data and files

The [replay input bundle](data/replay-inputs.zip) contains county inputs, initial epidemic counts, 12 weekly mobility matrices, fitted transmission rates, forecast-holdout reports, county adjacency, and source records. County FIPS codes are five-digit identifiers. Keep leading zeros when reading the data.

| File | What it contains |
| --- | --- |
| [County inputs](results/final_study/county_inputs.csv) | County population, demographic features, raw proxy values, and the percentile ranks used for simulation |
| [Reported and modeled weekly counts](results/final_study/weekly_proxy_infections.csv) | Weekly historical reports, the fitted replay, and the three demographic-planner series |
| [Infection totals](results/final_study/infection_totals.csv) and [allocation tests](results/final_study/allocation_tests.csv) | Infection counts, size and direction of differences, and p-values by planner and setting |
| [Prediction tests](results/final_study/prediction_tests.csv), [forecast errors](results/final_study/state_errors.csv), and [border tests](results/final_study/border_tests.csv) | The three additional comparisons and their test results |
| [Midpoint summary](results/summary.csv) and [midpoint runs](results/trials.csv) | Original masking experiment at the illustrative target of 3.5 million modeled infections |
| [Validation outputs](outputs/) and [run settings](results/final_study/manifest.json) | Additional result tables, settings, and checks |

The masking measure comes from the July 2020 NYT/Dynata survey, HHS non-hesitancy comes from May–June 2021 estimates, and flu uptake measures the share of eligible Medicare enrollees who received a flu vaccine in 2017. Other sources provide cases, population, demographic features, travel flows, and adjacency. [NYT cases and masking](https://github.com/nytimes/covid-19-data) · [HHS estimates](https://data.cdc.gov/Vaccinations/Vaccine-Hesitancy-for-COVID-19-County-and-local-es/q9mh-h2tw) · [County Health Rankings](https://www.countyhealthrankings.org/health-data/methodology-and-sources/data-documentation/national-data-documentation-2010-2023) · [Census population](https://www.census.gov/data/tables/time-series/demo/popest/2010s-counties-total.html) · [CDC Social Vulnerability Index](https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html) · [GeoDS mobility](https://github.com/GeoDS/COVID19USFlows-WeeklyFlows) · [Census adjacency](https://www.census.gov/geographies/reference-files/2010/geo/county-adjacency.html)

## How the tests work

A paired sign test counts which side has the better result in each pair, leaving out ties. For stochastic allocation experiments, a pair is the same random seed under two plans. The deterministic state-versus-county grid reports modeled differences for each setting. For prediction and forecasting, a pair is one jurisdiction scored two ways. For the border test, a pair is the two gaps summarized for one border. We use two-sided p-values and apply Holm correction within the allocation, prediction, and border test groups. The separate forecast comparison reports its unadjusted p-value. The sign tests tell us how consistently one side did better. The counts and errors show the size of the differences.

## Edit the ACM report

Open [`submission/final-report.tex`](submission/final-report.tex) to edit the text, equations, tables, or references. The file uses the ACM two-column conference layout (`acmart`, `sigconf`), with ACM publication metadata suppressed for this course report.

For Overleaf, upload `final-report.tex` and the [`figures/`](submission/figures/) folder into the same project and select `final-report.tex` as the main document. For a local build, run this from the repository root with Tectonic installed.

```bash
cd submission
tectonic -X compile final-report.tex
```

The build writes `submission/final-report.pdf`. The source contains its bibliography and reads the figures from the adjacent folder.

## Software package

The standalone software archive (1.50 MB) is distributed separately. It contains the complete Python source and tests, saved study results, a short installation manual, and the final report. Inside the archive, DOC/tests-and-results.md explains how each comparison was run and where to find the output.

After extracting the archive, open `README.txt` and run the setup commands from `SRC` with Python 3.11 or newer. Download the [prepared data ZIP](https://raw.githubusercontent.com/yoshspider/epidemic-responsiveness-optimization/0cf40ad132ac8e4fb0639646e5359b31d1e30ef1/data/replay-inputs.zip) separately and save it as `SRC/data/replay-inputs.zip` without extracting it. The data ZIP is 38.8 MB. The quick demo uses the existing unit tests and replay diagnostics.

## Reproduce the results

Run from the repository root with Python 3.11 or newer. The final replay reads the prepared bundle directly.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m epidemic.final_study --diagnostics-only
python -m epidemic.final_study
```

To reproduce the controlled state-versus-county grid, run `python -m analysis.controlled_allocation_grid` from the repository root. To regenerate the weekly proxy counts, run `python analysis/weekly_proxy_replay.py`. To download the public inputs and rebuild the calibration, run `python -m epidemic.data` followed by `python -m epidemic.us_weekly_case_calibration`. After calibration, `python -m epidemic.final_study --diagnostics-only --pack-inputs` rebuilds the portable data bundle. The additional validation scripts live in [analysis](analysis/) and write their tables to [outputs](outputs/). Start with [stage3.py](analysis/stage3.py) for the specification checks. Use `python -m epidemic.us_case_calibrated_proxy --target-baseline 3500000` for the original midpoint run.
