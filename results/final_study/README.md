# County behavior and epidemic intervention allocation

This study asks whether county-level behavioral information improves how a fixed intervention budget is allocated. We replay September 7 through November 29, 2020 with a mobility-coupled susceptible, infectious, and recovered (SIR) model. We compare three information settings for the planner, repeat the experiment with three behavioral proxies, and test whether county resolution and state borders matter.

[Final report (PDF)](../../submission/final-report.pdf) · [Prepared replay inputs](../../data/replay-inputs.zip) · [Midpoint replay archive](../README.md)

## Reported cases and weekly proxy trajectories

![Reported cases, the modeled no-added-intervention replay, and modeled infections for all three proxy planners](figures/reported-cases.png)

Gray bars are NYT-reported cases on eligible county-days. The dashed line is the calibrated model with no added intervention, evaluated across all modeled counties. The three colored lines show mean modeled weekly infections from 16 matched seeds at **weekly dose 0.2**, using the demographic planner in each proxy experiment. All three use the same weekly transmission rates, mobility, starting epidemic, and dose budget. Each experiment uses its own proxy ranks as the simulator's assumed responsiveness. The colored lines describe simulated intervention scenarios. The reported bars give historical context, and each proxy's allocation effect is measured against its own epidemic-only planner in the table below.

[Weekly data behind the chart](weekly_proxy_infections.csv) · [Reported case and calibration table](reported_cases.csv)

## Final replay results

At calibrated transmission and weekly dose 0.2, the demographic planner reduced modeled infections by **1.17% to 1.88%** relative to epidemic-only planning. Exact simulator scores yielded reductions of **4.66% to 6.19%**. Demographic predictions recovered about **25% to 32%** of the exact-score gain in these settings.

| Assumed county response | Epidemic-only mean infections | Demographic planner | Reduction | Exact-score planner | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| July masking | 2,301,197 | 2,258,747 | 1.84% | 2,168,269 | 5.78% |
| COVID-19 vaccine non-hesitancy | 2,558,098 | 2,528,287 | 1.17% | 2,438,983 | 4.66% |
| Medicare flu vaccine uptake | 2,417,929 | 2,372,545 | 1.88% | 2,268,185 | 6.19% |

Counts are means across 16 matched seeds, rounded to whole infections. Each reduction compares planners within the same proxy and budget. Both alternatives improved on epidemic-only planning in all 16 runs for each proxy above (Holm-adjusted p = 0.00519 per contrast). The proxies produce different baseline totals because each defines a different assumed response surface.

![Calibrated allocation gains and proxy prediction errors in held-out jurisdictions](figures/responsiveness.png)

### Budget and transmission sensitivity

We crossed weekly doses of 0.2, 0.4, 0.6, and 0.8 with fixed daily transmission coefficients at the same four levels. The fitted historical rates ranged from 0.127 to 0.181 per day, so the fixed coefficients are stress tests. Exact scores improved on epidemic-only planning in all 48 fixed-rate proxy comparisons. The demographic planner improved in 45. The three losses came from the flu-uptake predictor at daily transmission 0.6 and doses 0.2, 0.4, and 0.6. At dose 0.6, the predictor produced 3.47% more infections while exact flu scores produced 9.41% fewer. The chart reports changes relative to the epidemic-only plan, so negative values indicate more modeled infections.

![All 16 budget and transmission settings for each proxy and planner](figures/sensitivity.png)

### County versus state resolution

The two panels answer different questions. Forecasting compares **how finely the model represents transmission**. Allocation compares **how finely a planner can assign distinct doses**.

![Held-out forecast differences and county-planning results by budget and transmission](figures/state-resolution.png)

**Left panel — held-out forecast accuracy.** We fit the transmission specification using the first eight weeks. For each of the four weeks from November 2 to November 29, we reinitialize both models from the preceding reports and forecast seven days. One model simulates each county and sums the predicted cases by state. The other pools county populations and mobility into one SIR unit per state. Both are scored against the same reported cases. A state-day must cover at least 95% of that state's modeled population, and a jurisdiction must qualify on all 28 days to enter the chart.

For each jurisdiction we average its absolute daily prediction errors in cases per 100,000 people. Each dot shows **statewide SIR error minus aggregated county SIR error**. A dot to the right of zero means county SIR forecast the state's total more closely. A dot to the left means statewide SIR did better. The vertical ordering ranks the 41 differences. Errors averaged 20.81 for statewide SIR and 20.78 for county SIR. The county model had lower error in 22 jurisdictions, and the statewide model in 19 (paired sign-test p = 0.755). This comparison found little evidence of a consistent forecasting advantage at the state-total scale.

**Right panel — allocation.** The state planner selects one per-resident dose for each state each week, so all its counties receive the same dose per person. The county planner can choose different doses for counties in the same state. They share the national budget and use demographic estimates of the masking proxy. The state planner works with state-level averages of those estimates. Both schedules are evaluated in the same county simulator. Each cell shows **100 × (state plan infections − county plan infections) / state plan infections** for that budget and transmission setting. Positive values favor county planning. Under calibrated transmission and dose 0.2, county planning produced **8.97% fewer modeled infections**, about **222,710 fewer** on average (adjusted p = 0.00519). County planning improved outcomes in 13 of the 16 fixed-rate settings.

[Jurisdiction-level forecast errors](state_errors.csv) · [Paired allocation tests](allocation_tests.csv)

### Matched state borders

We matched 89 county triples across 20 state borders with no state appearing in more than one selected border. Each triple uses an anchor county, a demographically similar neighbor across the border, and a same-state neighbor at a similar demographic distance. Both distances were at most 0.75 standardized units, and their difference was at most 0.15.

| Proxy | Median gap across state lines (percentage points) | Median gap within states (percentage points) | Borders with larger cross-state gaps | Holm-adjusted p |
| --- | ---: | ---: | ---: | ---: |
| July masking | 3.80 | 4.15 | 13/20 | 0.263 |
| COVID-19 vaccine non-hesitancy | 5.19 | 0.00 | 18/20 | 0.00121 |
| Medicare flu vaccine uptake | 6.00 | 4.00 | 14/20 | 0.231 |

![Comparison of proxy gaps across state lines and within states](figures/border-matches.png)

Both gaps use the same anchor county and the same raw proxy. The **across-state gap** is the absolute difference between the anchor and its neighbor across the state line. The **within-state gap** is the absolute difference between the anchor and its matched neighbor in the same state. We express the gaps in percentage points. For example, in the first masking triple in the data, the anchor scored 75.75%, the across-state neighbor 80.40%, and the same-state neighbor 69.05%. The gaps are 4.65 and 6.70 percentage points. Subtracting the within-state gap from the across-state gap gives **-2.05 percentage points** for that triple, meaning the same-state pair was farther apart.

The **left panel** shows the median across-state gap and the median within-state gap, each calculated over all 89 triples. For the **right panel**, we first subtract the two gaps for each triple, then average those differences within each of the 20 borders. The bar is the median of those 20 border means. The two-sided sign test counts borders with positive and negative means, and Holm-adjusts across the three proxies. The right-panel bar can therefore differ from the difference between the left-panel bars. For masking, the across-state median is 3.80 and the within-state median is 4.15 percentage points, while the median of the border-level mean differences is +1.05.

HHS estimates incorporate state of residence and use Census microdata areas that can assign the same value to several counties. The result is consistent with state-level structure in the measure. The border design cannot isolate an effect of policy. [Matched triples](border_matches.csv) · [Border-level test summary](border_tests.csv)

## Additional validation on this branch

The final replay holds the response surface fixed for each proxy and compares information settings across a dose-and-transmission grid. The validation experiments under `analysis/` address a separate question: whether the apparent gain depends on the rank transform, the comparator, or the planner's ability to vary doses within a state. The report and 4 × 4 grid document the first experiment; the tables under `outputs/` document these additional checks.

| Check | What it found |
| --- | --- |
| Masking scale | The masking fraction has a standard deviation of about 0.11. Its percentile ranks have a standard deviation of about 0.29. Because the value enters the dose-response equation, ranking can materially change the assumed variation in intervention effects. In the specified raw-fraction check with zero mobility coupling, the benefit of exact county scores over the state-average benchmark was close to zero. |
| State-average comparator | In the cold-start comparison, the county predictor saved about 5,489 modeled infections relative to a planner with population-weighted state-average response scores and the same county-level action options. The 90% state-cluster bootstrap interval ranged from about 32,174 more infections to 42,656 fewer infections. The comparison leaves the incremental county predictor gain uncertain. |
| Scope of the allocation | Giving the planner room to vary doses within a state often produced a larger gain than giving it finer response estimates. The validation distinguishes **what the planner knows**, **where it can assign a distinct dose**, and **the geographic resolution of the SIR model**. |

[Scale diagnostics](../../outputs/stage01_falsification/stage0_transform_icc.csv) · [Specification contrasts](../../outputs/stage3_specification/inference.csv) · [State-clustered intervals](../../outputs/phase3_closed_inference/equivalence.csv) · [Analysis scripts and execution order](../../analysis/README.md)

## What the proxy results establish

The study compares **how well demographics predict a measured behavior**, **how much the predicted ranks help in the simulation**, and **whether a measured behavior represents the real response to extra spending**. The first two questions have data or simulation results here. The third would require observations of how behavior or transmission changes under additional intervention.

| Proxy | Constant-score mean absolute rank error | Ridge mean absolute rank error | Jurisdictions with lower ridge error |
| --- | ---: | ---: | ---: |
| July masking | 0.2500 | 0.2065 | 45/51 |
| COVID-19 vaccine non-hesitancy | 0.2500 | 0.2100 | 38/51 |
| Medicare flu vaccine uptake | 0.2499 | 0.1858 | 46/51 |

Masking is a reasonable pre-replay measure of reported protective behavior. Existing masking levels can also reflect mandates, access, and prior outreach, and they do not reveal how much additional effort would change behavior. Flu uptake was the easiest of the three measures for ridge to predict on average, yet it caused the three allocation losses in the grid. Mean rank error pools counties. An allocation decision weights those errors according to epidemic conditions, travel, population, and where money is spent. HHS non-hesitancy is a later, modeled attitude measure that already includes state-level information.

Exact scores are the upper-information benchmark **within each simulated response surface**. Their gains measure the value of giving the optimizer the scores the simulator uses. They do not establish which score is closest to the true response to intervention.

## Dataset guide

The [portable replay bundle](../../data/replay-inputs.zip) contains the prepared data needed for the final analysis. The pipeline reads it directly. County identifiers are five-digit FIPS strings. Retain leading zeros when importing the CSVs. The three proxies have usable values for **99.94% of the replay population**. The common observed counties define each percentile scale. Other counties remain in the network with a response score of 0.5 in every proxy comparison.

| Bundle member | Contents |
| --- | --- |
| `county_inputs.csv` | FIPS, county populations, demographic and socioeconomic features, three raw proxy fractions, the common-coverage flag, and three response ranks |
| `initial_replay.npz` | County order and initial population, susceptible, and infectious arrays |
| `mobility_0.npz` through `mobility_11.npz` | Sparse matrices for the 12 replay weeks, in the county order from `initial_replay.npz` |
| `weekly_tracking_fit.csv` and `continuous_summary.csv` | Historical weekly transmission fit and the estimate used for the chronological forecast comparison |
| `nyt_daily_reports.csv` | Case-report slice used for the forecast holdout |
| `county_adjacency2010.txt` | Census county adjacency for the border matches |
| `source_provenance.json` | Original source locations and downloaded-file records |

The July 2020 NYT masking score adds the share reporting “always,” the share reporting “frequently,” and half the share reporting “sometimes.” The HHS proxy is one minus modeled COVID-19 vaccine hesitancy from May 26 to June 7, 2021. The third proxy is the 2017 share of eligible Medicare enrollees receiving flu vaccination. Higher ranks are assigned greater modeled responsiveness in each proxy experiment. [NYT masking data](https://github.com/nytimes/covid-19-data/tree/master/mask-use) · [HHS county estimates](https://data.cdc.gov/Vaccinations/Vaccine-Hesitancy-for-COVID-19-County-and-local-es/q9mh-h2tw) · [HHS methodology](https://aspe.hhs.gov/system/files/pdf/265341/vaccine-hesitancy-COVID-19-Methodology.pdf) · [County Health Rankings documentation](https://www.countyhealthrankings.org/sites/default/files/media/document/2020%20Analytic%20Documentation_0.pdf)

Other inputs include historical COVID-19 cases, county populations, demographic characteristics, observed travel flows, and geographic adjacency. [NYT case archive](https://github.com/nytimes/covid-19-data) · [Census population estimates](https://www.census.gov/data/tables/time-series/demo/popest/2010s-counties-total.html) · [CDC Social Vulnerability Index](https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html) · [GeoDS mobility](https://github.com/GeoDS/COVID19USFlows-WeeklyFlows) · [Census county adjacency](https://www.census.gov/geographies/reference-files/2010/geo/county-adjacency.html)

## Methods and interpretation

The SIR model combines local infectious prevalence with exposure through the observed weekly travel network. The historical replay calibrated weekly transmission to reported cases on eligible county-days. The fitted no-added-intervention replay produced **7,027,919 modeled infections** across all modeled county-days. The observations used for the historical fit totaled **6,995,303 reported cases** on eligible county-days. Because weekly fitted counts match reported totals on the shared calibration days by construction, the historical fit is a calibration check. The November forecast comparison uses the first-eight-week estimate and scores a separate holdout. [Weekly reported and modeled counts](reported_cases.csv) · [Case comparison figure](figures/reported-cases.png)

Each planner minimizes cumulative modeled infections under the same population-weighted weekly budget. Epidemic-only planning assumes every county has the midpoint response of 0.5. It can still assign counties different doses based on epidemic conditions and mobility. The demographic planner receives predicted proxy ranks. The exact-score planner receives the ranks assigned to the simulator. All plans are evaluated under the same county-specific scores, initial state, mobility, transmission rates, and matched random draws.

The multiplier on infection hazard is `exp(-dose × responsiveness)`. A dose of 0.2 and a responsiveness score of 0.5 give a multiplier of about 0.905, a 9.5% reduction in daily hazard in that example. The budget, responsiveness score, and transmission coefficient are separate quantities. For fixed transmission of 0.6 and 0.8, the optimizer also considers a feasible statewide starting schedule to reduce sensitivity to the initial numerical solution.

Ridge predicts each proxy's percentile ranks using county population, density, income, poverty, unemployment, education, older age share, disability, single-parent households, limited English, lack of a vehicle, and lack of insurance. Five folds hold out entire states. Imputation, standardization, and fitting use the training folds. The L2 penalty is 10 and predictions are clipped to the interval from zero to one.

### How the statistical tests work

| Test | One paired observation | Positive difference favors |
| --- | --- | --- |
| Allocation | Two schedules evaluated with the same simulation seed | Fewer modeled infections under the tested plan |
| Prediction | One held-out jurisdiction's mean absolute proxy-rank errors under ridge and the constant 0.5 | Ridge |
| Forecast resolution | One jurisdiction's mean absolute daily case-rate errors over the 28-day holdout | Aggregated county SIR |
| Border | One selected border's mean of cross-state minus within-state absolute proxy gaps across matched triples | A larger cross-state gap |

Every test is an exact two-sided sign test. Count positive and negative differences, drop ties, and compare the count to a binomial distribution with equal probabilities of both signs. For example, 16 wins in 16 non-tied runs gives a raw p-value of 0.00003052. Holm correction is applied separately to the 170 allocation contrasts, three prediction tests, and three border tests. The single forecast-resolution test uses its raw p-value. These tests measure consistency of direction. The effect itself is shown by the infection totals, rank errors, or proxy gaps. In particular, allocation p-values describe variation across simulator seeds under the assigned response surface.

## Output files

| File | Unit and interpretation |
| --- | --- |
| [County inputs](county_inputs.csv) | One row per county. Proxy fractions and assumed response ranks are separate columns. |
| [Reported cases](reported_cases.csv) | One row per replay week. Eligible reported cases and fitted totals are listed separately from the whole-network modeled total. |
| [Weekly proxy trajectories](weekly_proxy_infections.csv) | The reported and fitted weekly counts plus one modeled mean for each demographic proxy planner at calibrated transmission and weekly dose 0.2. |
| [Allocation trials](allocation_trials.csv) | One row per budget, transmission setting, proxy, planner, and seed. There are 2,720 rows. |
| [Infection totals](infection_totals.csv) | One row per setting, proxy, and planner with mean, standard deviation, minimum, and maximum across 16 seeds. |
| [Allocation tests](allocation_tests.csv) | 170 paired contrasts. `fewer_pct` is the mean difference divided by the comparator mean and multiplied by 100. Positive favors the tested planner. |
| [Prediction tests](prediction_tests.csv) | Rank errors and jurisdiction-level tests for the three proxies. The displayed mean absolute errors pool counties. |
| [State forecast errors](state_errors.csv) | One row per jurisdiction with both mean absolute daily errors in cases per 100,000. |
| [Border matches](border_matches.csv) and [border tests](border_tests.csv) | Matched FIPS triples and tests summarized by proxy. Gap fields ending in `_pp` use percentage points. |
| [Run settings](manifest.json) | Scenario grid, simulator checks, forecast test, counts, case totals, coverage, and software versions. |

## Reproduce the final replay

Use Python 3.11 or newer. From the repository root, install the package and run the diagnostics or full study against the bundled inputs.

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m epidemic.final_study --diagnostics-only
python -m epidemic.final_study
```

The diagnostics produce the case, county, border, and forecast tables. The full run additionally optimizes schedules, evaluates paired simulations, and writes the complete allocation tables to `results/final_study/`. The published study used 60 optimizer iterations and 16 draws per configuration. To reproduce the reported-cases figure with the three proxy lines, install Matplotlib and run the chart script from the repository root.

```bash
python -m pip install matplotlib
python analysis/weekly_proxy_replay.py
```

To rebuild the portable dataset from the public sources and separately reproduce the original midpoint masking benchmark:

```bash
python -m epidemic.data
python -m epidemic.us_weekly_case_calibration
python -m epidemic.final_study --diagnostics-only --pack-inputs
python -m epidemic.us_case_calibrated_proxy --target-baseline 3500000
```

At the illustrative 3.5-million midpoint target, the archived estimates were 1.27% and 4.97% fewer infections with predicted and exact scores. The independent midpoint rerun yielded 1.27% and 5.00%. The final study's main comparison instead uses a fixed weekly dose of 0.2. [Midpoint summary](../summary.csv) · [Midpoint trial data](../trials.csv)

## Reproduce the additional validation

From the repository root, prepare the downloaded inputs and weekly calibration before running a validation script. Some experiments read the raw weekly travel files. The portable final-replay bundle is sufficient for the earlier quick start.

```bash
python -m pip install -e .
python -m epidemic.data
python -m epidemic.us_weekly_case_calibration
python -m epidemic.paired_tests
python -m epidemic.state_resolution
python analysis/stage3.py
```

The [analysis guide](../../analysis/README.md) lists all scripts, their dependencies, and their output directories. The small CSV and JSON results are versioned under [outputs](../../outputs).
