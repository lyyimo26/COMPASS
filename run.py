import argparse
import csv
import json
from pathlib import Path

import numpy as np

from model.events import EVENTS
from model.policy import compile_effect, number, summarize_economics
from model.simulation import simulate
from model.utility import validate_utility


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate(config, policy, pop, utility):
    if not len(pop):
        raise ValueError("The population is empty")
    for key in "age female bmi hba1c sbp ldl hdl ln_trig creatinine smoker college".split():
        if key not in pop.dtype.names or not np.isfinite(pop[key]).all():
            raise ValueError(f"Missing or nonfinite values in {key}")
        if key in ("female", "smoker", "college") and not np.isin(pop[key], [0, 1]).all():
            raise ValueError(f"Use 0 or 1 for {key}")
        if key not in ("female", "smoker", "college", "ln_trig") and (pop[key] <= 0).any():
            raise ValueError(f"Expected positive values in {key}")
    if np.min(pop["age"]) < 20:
        raise ValueError("Minimum age is 20 years")
    if type(config["years"]) is not int or config["years"] < 1:
        raise ValueError("Expected a positive integer horizon")
    for key in ("effect_years", "cost_years"):
        if type(policy[key]) is not int or not 0 <= policy[key] <= config["years"]:
            raise ValueError(f"Invalid {key}")
    for key in ("annual_cost", "startup_cost", "wtp_per_qaly"):
        number(policy[key])
    for key in ("annual_diabetes_cost", "discount_cost", "discount_qaly"):
        number(config[key])
    rates = config["incidence_age_rates"]
    ages = rates["lower_age"]
    if (not ages or len(ages) != len(rates["annual_hazard"]) or
            min(pop["age"]) < ages[0] or not np.all(np.diff(ages) > 0)):
        raise ValueError("Check the incidence age bands")
    for value in ages + rates["annual_hazard"]:
        number(value)
    for sex in ("male", "female"):
        for age in range(20, 100, 5):
            number(config["mortality_rates"][sex][str(age)])
    validate_utility(utility, EVENTS)


def main():
    parser = argparse.ArgumentParser(description="Run the COMPASS worked example.")
    parser.add_argument("--population", type=Path, default=ROOT / "example/population.csv")
    parser.add_argument("--policy", type=Path, default=ROOT / "example/policy.json")
    parser.add_argument("--parameters", type=Path, default=ROOT / "parameters")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--seed", type=int, default=73041)
    args = parser.parse_args()
    config = read(args.parameters / "settings.json")
    risk = read(args.parameters / "risk.json")
    utility = read(args.parameters / "utility.json")
    policy = read(args.policy)
    people = np.atleast_1d(np.genfromtxt(args.population, delimiter=",", names=True, dtype=float))
    validate(config, policy, people, utility)
    config["economic_decision_scope"] = "Illustrative cohort, diabetes care and policy implementation"
    ratio = compile_effect(policy, people)
    if np.any(~np.isfinite(ratio)) or np.any(ratio <= 0):
        raise ValueError("Invalid policy hazard ratio")
    rows = []
    for arm in ("baseline", "policy"):
        rows.extend(simulate(config, people, risk, utility, policy, ratio, arm, args.seed))
    args.output.mkdir(exist_ok=True, parents=True)
    path = args.output / "annual.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summarize_economics(path, config, policy)
    print(f"Worked example completed for {len(people)} people. Results in {args.output}")


if __name__ == "__main__":
    main()
