# COMPASS Model and Worked Example

## 1. Overview

COMPASS uses individual-level microsimulation to estimate how a change in beverage intake affects type 2 diabetes incidence, complications, deaths, quality-adjusted life-years (QALYs) and costs. It follows the same people under a baseline scenario and a policy scenario.

The example follows 2,500 synthetic adults for 20 years. A hypothetical policy reduces purchases of sugar-sweetened beverages (SSBs) by 20%. Intake falls by the same percentage. **To use your own data, run the example once and follow sections 5 and 6.**

## 2. Installation

Extract the ZIP. Open a terminal in the folder containing `run.py` and `requirements.txt`. Use Python 3.10 or later and install NumPy.

| System | Install | Run |
| --- | --- | --- |
| macOS or Linux | `python3 -m pip install -r requirements.txt` | `python3 run.py` |
| Windows PowerShell | `py -3 -m pip install -r requirements.txt` | `py -3 run.py` |

If you use an active virtual environment, use `python` in place of `python3` or `py -3`.

## 3. Running the Example

Compare `results/` with `example/results/`. The default run produces 40 annual records, 20 per scenario. Expect 408 new diabetes cases in the baseline scenario and 397 under the policy.

Both scenarios use the same random numbers. Keep the seed (default `73041`) and row order fixed when comparing policies. Use a different `--output` folder for each run to preserve earlier results.

## 4. File Structure

| Path | Contents |
| --- | --- |
| `run.py` and `model/` | Command-line interface, policy effects, disease progression, utilities and costs |
| `example/population.csv` | One row per synthetic adult |
| `example/policy.json` | Policy assumptions, exposure–response estimate and implementation costs |
| `parameters/` | `settings.json`, `risk.json` and `utility.json`, including parameter sources |
| `example/results/` | Expected outputs for the supplied example |

## 5. Model Inputs

Create a folder called `local` beside `run.py`. Replace the rows in a copy of `example/population.csv` and save it as `local/population.csv`. Use one header row, commas between fields and decimal points. Supply numeric values without units and resolve missing values first.

Each row represents one equally weighted adult aged 20 or older. Everyone enters without diabetes or prior modeled complications. The equations assign the same “other race” category to all participants. Including survey weights, individual race categories, prevalent diabetes or prior events requires changes to the simulation code.

| CSV column | Definition and coding |
| --- | --- |
| `age` | Age at entry, in years |
| `female` | 1 for female, 0 for male |
| `bmi` | Body mass index, kg/m² |
| `hba1c` | HbA1c assumed at diabetes onset, in percent. Enter 7 for 7% |
| `sbp` | Systolic blood pressure, mm Hg |
| `ldl`, `hdl` | LDL and HDL cholesterol, mg/dL |
| `ln_trig` | Natural logarithm of triglycerides measured in mg/dL. For 150 mg/dL, enter 5.0106 |
| `creatinine` | Serum creatinine, mg/dL |
| `smoker`, `college` | Smoking and college education indicators, each coded 1 for yes and 0 for no |
| `ssb_ml` | Daily SSB intake before the policy, mL/person/day. Zero is valid. |

Keep the clinical column names as shown. If your intake column is called `drink_ml`, set `intake_mapping` to `{"SSB": "drink_ml"}` in the policy file. Convert household purchases to individual daily intake before using them as baseline intake.

## 6. Adapting the Model

### A. Specify the policy

Copy `example/policy.json` to `local/policy.json`. Edit the copy in a text editor. For a 10% decrease in purchases, change `ratios.SSB` from `0.8` to `0.9`. The ratio is purchases after the policy divided by purchases before it. With `purchase_to_intake` set to `1.0`, a person who drank 300 mL/day now drinks 270 mL/day. A value of `0.5` gives 285 mL/day.

Choose the `mechanism` that matches your evidence.

| Evidence | Setting and inputs |
| --- | --- |
| Change in purchases | `purchase_ratio` uses `ratios`, `intake_mapping` and `purchase_to_intake` (0 to 1). |
| Change in intake | `intake_ratio` applies `ratios` directly to the mapped intake columns. |
| Absolute change in daily intake | `dose_change` applies the same `mean_daily_dose_change` to everyone. A reduction of 1 g/day is `-1`. Match `dose_unit` and `risk.unit` (`g/day` or `mL/day`). |
| Price change | `price` uses `price_change` (0.20 for a 20% increase), `pass_through`, `intake_mapping`, `purchase_to_intake` and a `matrix` of Marshallian elasticities. Set `matrix.definition` to `"Marshallian"`. Order the rows (quantities) and columns (prices) of `matrix.coefficients` by `matrix.categories`. Include unchanged prices as zero changes. |

Match `risk.relative_hazard` to the exposure and dose in `risk.per_unit`. The three volume-based mechanisms use mL/day. The example uses a relative risk of 1.25 per 354.88 mL/day as a hazard ratio. Update `risk_source` when changing the estimate.

### B. Enter local rates, costs and utilities

Copy the entire `parameters/` folder to `local/parameters/`. Keep all three JSON files and update sources when replacing values. The example incidence and mortality hazards are illustrative.

For a 10-year analysis, set `years` to `10` in `local/parameters/settings.json`. In `local/policy.json`, set `effect_years` and `cost_years` to `10` if the effect and costs persist throughout follow-up.

| File and field | What to enter |
| --- | --- |
| `settings.json`, `incidence_age_rates` | Pair increasing `lower_age` values with annual diabetes hazards in `annual_hazard`. For age bands 20–39, 40–59 and 60+, use `[20, 40, 60]` and three corresponding hazards. The first band must cover the youngest participant. |
| `settings.json`, `mortality_rates` | Annual mortality hazards before diabetes, separately for `male` and `female`. Retain every 5-year band from `"20"` through `"95"`. The last band covers ages 95 and older. |
| `settings.json`, `years`, `discount_cost`, `discount_qaly` | Follow-up in whole years and annual discount rates as decimals, such as `0.03` for 3%. |
| `settings.json`, `annual_diabetes_cost` | Cost per person-year with diabetes. The model applies one rate to time lived with diabetes. |
| `policy.json`, `effect_years`, `cost_years` | Years the policy affects diabetes incidence and years it incurs recurring costs. Set each between 0 and `years`. |
| `policy.json`, `startup_cost`, `annual_cost` | One-time and annual costs for the **whole simulated cohort**. Scale national costs to the population represented by your rows. |
| `policy.json`, `wtp_per_qaly` | Willingness to pay for one additional QALY. Express all monetary inputs in the same currency and price year. The `currency` and `price_year` fields in `settings.json` label the outputs without converting amounts. |

Enter hazards on a per-person-year scale. For example, an incidence rate of 8 per 1,000 person-years corresponds to `0.008`. An annual probability and an annual hazard are different quantities.

In `risk.json`, preserve equation names, predictor definitions and units when updating coefficients. In `utility.json`, align `lower_age`, `norm` and `reference_burden` by age band. Enter utility decrements as nonpositive coefficients with sources. The model uses the largest decrement within each complication group. It checks for the US EQ-5D-3L value set. A different instrument or value set requires adapting the utility code.

### C. Run the local analysis

Run from the folder containing `run.py`. On Windows, replace `python3` with `py -3`. Each omitted input option uses its original example file or folder.

```sh
python3 run.py --population local/population.csv --policy local/policy.json --parameters local/parameters --output results_local --seed 73041
```

Check the population size and expect two annual records per year. For a simple test, copy `local/policy.json` to `local/check.json`. For the single SSB purchase example, set `ratios.SSB` to `1.0` and both `startup_cost` and `annual_cost` to `0` in the copy. Run the command again with `--policy local/check.json --output results_check`. Incremental QALYs and incremental total cost should both equal zero.

## 7. Interpreting the Outputs

**`annual.csv`** gives cohort totals for each year and scenario. `incident_t2dm` and `deaths` count new cases and deaths during the year. To calculate cases prevented, subtract total policy cases from total baseline cases. In the example, 408 − 397 = 11. `alive_end` and `t2dm_alive_end` are year-end counts. Costs and QALYs are discounted from midyear, with start-up costs at time zero.

**`economic_results.json`** reports policy minus baseline over the full time horizon. A negative incremental total cost indicates savings. Incremental net monetary benefit equals the willingness to pay per QALY multiplied by incremental QALYs, less incremental total cost. A positive value favors the policy. The model reports an incremental cost-effectiveness ratio (`icer`) when both QALYs and costs increase. Otherwise the field is `null`.
