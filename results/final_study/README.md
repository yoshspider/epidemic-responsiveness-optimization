# Behavioral responsiveness in the fall 2020 replay

## What to present first

The original test suite passed, and the paired-binomial simulation agreed exactly with the original implementation on a test case. The original zero-intervention replay produced 7,027,919 modeled infections. At the paper's illustrative 3.5-million target, rerunning starting commit 06a76b3 gave the county-demographic predictor a **1.27%** reduction and the exact-score planner a **5.00%** reduction against the epidemic-only planner. The archived estimates were 1.27% and 4.97%.

The extension retains the paper's 12-week retrospective replay, observed weekly mobility, continuous daily SIR updates, population-weighted weekly dose constraint, and exponential response to spending. The three planners receive a constant response of 0.5, a county score estimated by ridge regression, or the exact response score assigned in that simulation. Each comparison uses the same response surface, start, mobility, budget, and random draws. Exact scores represent the upper-information benchmark within that simulation. The exact-score optimizer can start from either comparator's feasible schedule. The link between those proxy scores and the real effect of added spending remains an empirical question.

## What the counts and scores mean

There were **6,995,303 reported COVID-19 cases** on the NYT county-days eligible for calibration from September 7 through November 29, 2020. Eligible days had usable, nonnegative daily reports and consistent starting county case totals. Unreported infections are not captured in that count. The deterministic replay with no added simulated intervention produced **7,027,919 modeled infections** over all counties. Its total is larger in part because that column includes county-days outside the reporting mask. Transmission was fit to the reported weekly totals on the eligible county-days, so this comparison is a calibration check.

The intervention tables report simulated new infections summed across counties and days. For each trial the count is the starting susceptible population minus the ending susceptible population. We average that total across 16 seeds. Historical reported cases are a separate quantity from those counterfactual results.

![Weekly reported cases and calibrated no-added-intervention totals](figures/reported-cases.png)

[Weekly case counts and calibrated totals](reported_cases.csv)

### What a constant response of 0.5 does

The epidemic-only planner treats each county as having the same middle responsiveness score, 0.5 on a 0-to-1 scale. Each proxy's ranks are centered near 0.5, so this gives the comparison planner a common midpoint. It can still give counties different doses using epidemic conditions and mobility. During evaluation, all planners face the same county-specific scores assigned by the simulator for that proxy.

In the paper's dose-response equation, the infection hazard multiplier is exp(-dose × responsiveness). At a per-resident dose of 0.2 and a score of 0.5, the multiplier is exp(-0.1), about 0.905. That cuts the daily infection hazard by about **9.5%** for that example. The 0.5 is a score, and the weekly budget is a separate input. A fixed transmission coefficient such as 0.2 is also a separate input to the SIR hazard, which depends on local and travel-related infection prevalence.

### What ridge predicts

Ridge predicts each proxy's county percentile rank from population, density, per-capita income, poverty, unemployment, education, age 65+, disability, single-parent households, limited English, lack of a vehicle, and lack of insurance. Case counts and mobility enter the allocation model separately. The ridge inputs are the demographic and socioeconomic features. Ridge is a linear regression with an L2 penalty. The penalty is set to 10 to shrink coefficients.

Five folds hold out entire states. In each fold the pipeline fits imputation medians, scaling, and regression coefficients using only training counties with a measured proxy. It predicts held-out counties and clips their scores to [0, 1]. Predictions outside the comparison's common proxy coverage receive the neutral value 0.5. We fit a separate ridge model for each proxy.

### How the statistical tests work

1. **Allocation tests.** A pair is one random seed evaluated under two schedules. Each planner in the pair starts from the same epidemic state and uses the same transmission rates, mobility, simulated responsiveness, budget, and daily random draws. The paired difference is infections under the comparison planner minus infections under the planner being tested. Positive values favor the tested planner. Examples include ridge versus epidemic-only, exact scores versus ridge, and county versus statewide ridge planning. The reported percent reduction is the mean paired difference divided by the comparison planner's mean total.
2. **Ridge prediction tests.** A pair is one held-out jurisdiction. We calculate each jurisdiction's mean absolute rank error for the constant 0.5 and for ridge. The sign of constant error minus ridge error tells us whether ridge was closer to the measured proxy in that jurisdiction. The headline MAEs pool counties, but each jurisdiction contributes one sign to the test.
3. **State versus county forecast test.** A pair is one state or state-equivalent jurisdiction with a complete 28-day scoring window. We compare mean absolute daily error per 100,000 on the same reporting support for both models. A positive statewide-minus-county error favors the county model. There were 22 positive and 19 negative differences, giving p = 0.755.
4. **Border tests.** For each matched triple we subtract the within-state absolute proxy gap from the cross-state absolute gap, both measured from the same anchor county. We average those differences by border and test the sign of each border mean. Twenty selected state borders share no states. For HHS, 18 of 20 border means were positive. Here **pp means percentage points**. For example, 45% minus 40% is 5 pp. The median excess gap is computed from the border means, so it can differ from subtracting the two overall median gaps.

All four use the **exact two-sided sign test**. Ties are removed. Under the null, positive and negative differences are equally likely, so the number of positive signs follows Binomial(n, 0.5), where n is the number of non-tied pairs. The two-sided p-value doubles the smaller binomial tail, capped at 1. For example, 16 wins and zero losses gives 2 × (0.5)^16 = 0.00003052 before adjustment.

We use Holm's adjustment separately across allocation contrasts, across the three prediction tests, and across the three border tests. The one forecast-resolution test is reported without a multiple-testing adjustment. The expanded allocation family contains 170 contrasts. The sign test treats different units within a test as independent. Shared geography and common training data can make the state-based p-values approximate, so read them alongside their effect sizes. Within a family, sort the raw p-values from smallest to largest, multiply them by the number of tests still under consideration, then enforce nondecreasing adjusted values capped at 1.

The allocation tests quantify consistency across simulated randomness under the fitted model. A small p-value can accompany a small practical effect, so report the absolute difference and the percentage alongside it. The observational border comparison tests for state-linked gaps in the proxies. It cannot isolate a causal policy effect.

## Does the predictor recover part of the gain?

| Assumed response score | Demographic predictor | Exact score | Exact-score gain recovered |
| --- | ---: | ---: | ---: |
| July masking | 1.84% | 5.78% | 32% |
| COVID-19 vaccine non-hesitancy | 1.17% | 4.66% | 25% |
| Medicare flu vaccine uptake | 1.88% | 6.19% | 30% |

Each entry is the reduction in mean modeled infections relative to epidemic-only allocation under the same assumed response and calibrated weekly transmission rates. The weekly mean dose is 0.2. Both planners improved on epidemic-only planning in all 16 paired draws for each proxy (adjusted p = 0.0052). The sensitivity analysis crosses weekly doses and daily transmission coefficients of 0.2, 0.4, 0.6, and 0.8. The fixed rates are stress tests above the fitted fall 2020 range of 0.127-0.181 per day. At transmission 0.6 and 0.8, the county optimizer also considers a feasible statewide starting schedule under the same information and budget. This addresses a documented poor local solution at high transmission. The model, budget, and paired draws are the same.

Ridge uses population, density, and 2018 CDC Social Vulnerability Index characteristics. Five folds hold out entire states. Held-out mean absolute error on the response-rank scale fell from about 0.25 with the constant baseline to 0.207 for masking, 0.210 for non-hesitancy, and 0.186 for flu uptake. The state-paired improvements passed the Holm-adjusted two-sided sign tests for all three proxies. These tests measure how well the model predicts the observed proxies. The allocation tests separately measure whether those predictions improve the simulated planning outcome. [Prediction tests](prediction_tests.csv) · [Paired allocation tests](allocation_tests.csv) · [Trial-level infections](allocation_trials.csv)

## Budget and transmission sensitivity

Each cell shows the reduction in modeled infections versus epidemic-only planning for the demographic predictor and the exact-score planner, in that order. The reference model and assumed responsiveness are held fixed within a comparison.

| Weekly dose | Daily transmission | July masking | COVID non-hesitancy | Medicare flu uptake |
| ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.2 | 2.57% / 7.93% | 1.48% / 6.30% | 2.45% / 8.47% |
| 0.2 | 0.4 | 2.61% / 3.32% | 2.33% / 3.26% | 1.11% / 2.71% |
| 0.2 | 0.6 | 6.42% / 6.47% | 6.50% / 6.68% | -1.32% / 3.41% |
| 0.2 | 0.8 | 6.76% / 6.81% | 6.40% / 6.47% | 1.23% / 4.66% |
| 0.4 | 0.2 | 5.73% / 13.49% | 4.86% / 12.45% | 0.98% / 9.66% |
| 0.4 | 0.4 | 7.65% / 10.77% | 5.92% / 9.50% | 4.17% / 7.82% |
| 0.4 | 0.6 | 3.15% / 3.19% | 3.21% / 3.65% | -3.20% / 6.46% |
| 0.4 | 0.8 | 9.74% / 9.74% | 9.83% / 9.86% | 2.74% / 9.92% |
| 0.6 | 0.2 | 9.53% / 22.50% | 10.16% / 23.59% | 0.96% / 13.22% |
| 0.6 | 0.4 | 11.12% / 16.86% | 8.08% / 14.21% | 5.85% / 11.54% |
| 0.6 | 0.6 | 11.74% / 11.97% | 7.04% / 15.54% | -3.47% / 9.41% |
| 0.6 | 0.8 | 4.99% / 7.20% | 12.00% / 12.07% | 1.35% / 11.00% |
| 0.8 | 0.2 | 13.30% / 31.37% | 15.27% / 34.41% | 1.31% / 17.02% |
| 0.8 | 0.4 | 28.06% / 31.75% | 3.78% / 26.59% | 7.05% / 17.58% |
| 0.8 | 0.6 | 16.72% / 18.78% | 16.25% / 18.64% | 1.62% / 15.81% |
| 0.8 | 0.8 | 0.33% / 12.00% | 8.78% / 14.23% | 2.66% / 12.59% |

Across the calibrated replay and fixed-rate grid, 170 of 170 allocation contrasts had Holm-adjusted p below 0.05. A small p-value can indicate a consistent increase as well as a consistent reduction. For example, at dose 0.6 and transmission 0.6, the flu-uptake predictor increased modeled infections by 3.47%, while exact flu scores reduced them by 9.41%.

[Absolute infection totals by planner](infection_totals.csv) · [All allocation tests](allocation_tests.csv) · [All 2,720 individual trial totals](allocation_trials.csv)

## Does state aggregation matter?

In the four-week chronological holdout, state-level incidence forecasts from the aggregated county model and the statewide SIR had mean absolute errors of **20.78 and 20.81 cases per 100,000 people per day**. The state-paired sign test gave **p = 0.755** across 41 states or state-equivalent jurisdictions with full coverage of the scoring window. Each weekly forecast starts from the same reports available before that week. Both models use the transmission specification fitted on the first eight weeks, and forecast errors are scored on shared county reporting support. The state SIR preserves county mobility folded into state-to-state exposure, including within-state flow.

A separate planning comparison uses July masking and the same demographic county predictions for both resolutions. The statewide SIR plans one dose per resident within each state using population-weighted predictions. Both policies are evaluated in the same county simulator. Under calibrated transmission and weekly dose 0.2, the county plan produced **8.97% fewer modeled infections** than the statewide plan (222,710 on average, adjusted p = 0.0052). This comparison uses masking and evaluates allocation within the county simulator. [Forecast errors by state](state_errors.csv) · [Paired allocation tests](allocation_tests.csv)

## Do matched counties differ across state lines?

| Proxy | Cross-state median absolute gap | Within-state median absolute gap | Holm-adjusted p |
| --- | ---: | ---: | ---: |
| July masking | 3.80 pp | 4.15 pp | 0.263 |
| COVID-19 vaccine non-hesitancy | 5.19 pp | 0.00 pp | 0.0012 |
| Medicare flu vaccine uptake | 6.00 pp | 4.00 pp | 0.231 |

The comparison uses 89 triples across 20 state borders that share no states. Each triple pairs a county with a demographically close Census neighbor across the state line and a neighbor in the same state at a similar demographic distance. Matching uses pre-pandemic poverty, age, minority population share, unemployment, education, population, and density. Both neighbors must fall within 0.75 standardized units of the anchor in root-mean-square demographic distance, and the two distances must differ by no more than 0.15. Counties appear once. The two-sided sign test uses each border's mean excess gap, with Holm correction across the three proxies.

HHS estimates county non-hesitancy from survey models that include state of residence and demographic data. It apportions estimates from Census microdata areas to counties, which can give multiple counties the same value. The sharp border pattern is consistent with state-linked variation already built into those estimates. The design cannot isolate policy from how HHS estimated the measure or other state differences. The masking and flu results are inconclusive at this sample size. [Border tests](border_tests.csv) · [Matched triples](border_matches.csv) · [HHS methodology](https://aspe.hhs.gov/system/files/pdf/265341/vaccine-hesitancy-COVID-19-Methodology.pdf)

## Datasets and analysis choices

The [portable inputs](../../data/replay-inputs.zip) contain the aligned county table, fitted rates, initial compartments, all 12 mobility matrices, case reports used for the forecast check, Census adjacency, and source download records. Datasets use five-digit county FIPS keys. The three proxies have usable values for 99.94% of the replay population. Those common observations define each percentile scale. Counties with a missing proxy stay in the epidemic network with the neutral response of 0.5 in all three experiments. At each budget and rate, the paired two-sided sign tests use 16 matched simulation seeds. Holm adjustment covers all allocation contrasts. Statistical significance here reflects the consistency of simulated differences across those draws.

The paper's July NYT masking measure remains the primary replay proxy. HHS vaccine non-hesitancy is a retrospective sensitivity input from May 26 to June 7, 2021. The added flu measure is the 2017 share of eligible Medicare enrollees receiving flu vaccine and predates the replay. It reflects actual uptake in that population and may partly reflect vaccine access. Each world assigns a different proxy as the model's response score, so compare each planner to its own world's epidemic-only baseline. [NYT masking data](https://github.com/nytimes/covid-19-data/tree/master/mask-use) · [HHS county estimates](https://data.cdc.gov/Vaccinations/Vaccine-Hesitancy-for-COVID-19-County-and-local-es/q9mh-h2tw) · [County Health Rankings 2020 documentation](https://www.countyhealthrankings.org/sites/default/files/media/document/2020%20Analytic%20Documentation_0.pdf) · [Census adjacency](https://www.census.gov/geographies/reference-files/2010/geo/county-adjacency.html)

The model inputs retain the original NYT case reports, Census population estimates, CDC SVI, and GeoDS mobility. [NYT case reports](https://github.com/nytimes/covid-19-data) · [Census county population estimates](https://www.census.gov/data/tables/time-series/demo/popest/2010s-counties-total.html) · [CDC SVI data](https://www.atsdr.cdc.gov/place-health/php/svi/svi-data-documentation-download.html) · [GeoDS mobility](https://github.com/GeoDS/COVID19USFlows-WeeklyFlows)

## Numerical results and statistical tests

The tables report two-sided paired sign tests. Allocation compares matched simulation seeds, prediction compares held-out jurisdictions, and the border analysis compares state-disjoint border groups. Holm adjustment is applied within each family of contrasts.

### Original replay verification

| Planner | Original replay mean infections | Reproduced mean infections | Reproduced reduction |
| --- | ---: | ---: | ---: |
| Epidemic only | 3,500,157 | 3,500,127 | Reference |
| Demographic predictor | 3,455,778 | 3,455,836 | 1.27% |
| Exact masking score | 3,326,142 | 3,325,201 | 5.00% |

### Calibrated allocation and prediction

![Modeled gains and holdout prediction errors](figures/responsiveness.png)

| Proxy | Epidemic-only mean infections | Predictor mean infections | Exact-score mean infections | Wins versus baseline, ridge / exact | Raw p, ridge / exact | Holm p, ridge / exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| July masking | 2,301,196 | 2,258,746 | 2,168,269 | 16/16, 16/16 | 3.05176e-05 / 3.05176e-05 | 0.00518799 / 0.00518799 |
| COVID non-hesitancy | 2,558,098 | 2,528,286 | 2,438,983 | 16/16, 16/16 | 3.05176e-05 / 3.05176e-05 | 0.00518799 / 0.00518799 |
| Medicare flu uptake | 2,417,929 | 2,372,545 | 2,268,185 | 16/16, 16/16 | 3.05176e-05 / 3.05176e-05 | 0.00518799 / 0.00518799 |

| Proxy | Constant MAE | Predictor MAE | Better jurisdictions | Raw p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| July masking | 0.2500 | 0.2065 | 45/51 | 1.8324e-08 | 3.6647e-08 |
| COVID non-hesitancy | 0.2500 | 0.2100 | 38/51 | 0.00062104 | 0.00062104 |
| Medicare flu uptake | 0.2499 | 0.1858 | 46/51 | 2.328e-09 | 6.984e-09 |

### Budget and transmission sensitivity

![Four budget and transmission comparisons](figures/sensitivity.png)

[All 170 allocation tests](allocation_tests.csv) · [Absolute modeled infection totals by planner](infection_totals.csv) · [All 2,720 trial-level totals](allocation_trials.csv)

### Geographic resolution

![Forecast errors and allocation by geographic resolution](figures/state-resolution.png)

| Test | Effect | Positive pairs | Raw p | Holm p |
| --- | ---: | ---: | ---: | ---: |
| County vs statewide forecast | 20.78 vs 20.81 MAE | 22/41 | 0.75523 | One test |
| County vs statewide allocation, dose 0.2, transmission calibrated | 8.97% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.2, transmission 0.2 | 13.00% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.2, transmission 0.4 | 3.17% more infections | 0/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.2, transmission 0.6 | 0.13% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.2, transmission 0.8 | 1.16% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.4, transmission 0.2 | 14.99% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.4, transmission 0.4 | 4.46% more infections | 0/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.4, transmission 0.6 | 0.14% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.4, transmission 0.8 | 0.04% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.6, transmission 0.2 | 15.84% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.6, transmission 0.4 | 9.20% more infections | 0/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.6, transmission 0.6 | 1.73% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.6, transmission 0.8 | 0.04% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.8, transmission 0.2 | 16.49% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.8, transmission 0.4 | 1.05% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.8, transmission 0.6 | 0.40% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |
| County vs statewide allocation, dose 0.8, transmission 0.8 | 4.95% fewer infections | 16/16 | 3.05176e-05 | 0.00518799 |

[State-by-state forecast errors](state_errors.csv)

### Matched state borders

![Matched county gaps within states and across borders](figures/border-matches.png)

| Proxy | Matched triples | Cross-state median, pp | Within-state median, pp | Median border excess, pp | Positive borders | Raw p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| July masking | 89 | 3.80 | 4.15 | 1.05 | 13/20 | 0.26318 | 0.26318 |
| COVID non-hesitancy | 89 | 5.19 | 0.00 | 4.60 | 18/20 | 0.00040245 | 0.0012074 |
| Medicare flu uptake | 89 | 6.00 | 4.00 | 1.14 | 14/20 | 0.11532 | 0.23064 |

[Matched county triples](border_matches.csv) · [Border tests](border_tests.csv) · [Aligned county data](county_inputs.csv) · [Reproducible input bundle](../../data/replay-inputs.zip)
