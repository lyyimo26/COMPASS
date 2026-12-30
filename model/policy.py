import csv
import json
import math

import numpy as np


def response(matrix, price_ratios):
    categories = matrix['categories']
    if not categories or len(set(categories)) != len(categories):
        raise ValueError('Categories must be nonempty and unique')
    if 'Marshallian' not in matrix['definition']:
        raise ValueError('Consumption response requires uncompensated Marshallian elasticities')
    if set(price_ratios) != set(categories):
        raise ValueError('Provide every price category exactly once; do not impute missing prices')
    p = [price_ratios[c] for c in categories]
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in p):
        raise ValueError('Price ratios must be finite and positive')
    e = matrix['coefficients']
    if len(e) != len(categories) or any(len(row) != len(categories) for row in e):
        raise ValueError('Matrix dimension does not match category labels')
    if any(isinstance(x, bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for row in e for x in row):
        raise ValueError('Matrix coefficients must be finite; missing is not zero')
    q = [math.exp(sum(b * math.log(x) for b, x in zip(row, p))) for row in e]
    if any(not math.isfinite(x) or x < 0 for x in q):
        raise ValueError('Price shock outside valid approximation: negative/nonfinite quantity')
    return dict(zip(categories, q))


def number(value, low=0):
    if type(value) not in (int, float) or not math.isfinite(value) or value < low:
        raise ValueError(f"Expected finite number >= {low}, got {value!r}")
    return value


def column(pop, key):
    if key not in pop.dtype.names:
        raise ValueError(f"Unknown exposure field: {key}")
    values = pop[key]
    if np.any(~np.isfinite(values)):
        raise ValueError(f"Missing or nonfinite population field: {key}")
    return values


def compile_effect(policy, pop):
    method = policy["mechanism"]
    risk = policy["risk"]
    if method == "dose_change":
        if risk["unit"] != policy["dose_unit"] or risk["unit"] not in ("g/day", "mL/day"):
            raise ValueError("Dose change and dose-response units must agree")
        change = policy["mean_daily_dose_change"]
        if type(change) not in (int,float) or not math.isfinite(change):
            raise ValueError("Dose change must be finite")
        dose = number(risk["per_unit"])
        rr = number(risk["relative_hazard"])
        if dose == 0 or rr == 0:
            raise ValueError("Dose and relative hazard must be positive")
        return np.full(len(pop), np.exp(np.log(rr) * change / dose))
    if risk["unit"] != "mL/day":
        raise ValueError("Volume response requires a risk estimate per mL/day dose")
    if method == "price":
        pt = number(policy["pass_through"])
        prices = {k: 1+number(v,-1)*pt for k,v in policy["price_change"].items()}
        ratios = response(policy["matrix"], prices)
    elif method in ("purchase_ratio","intake_ratio"):
        ratios = {k:number(v) for k,v in policy["ratios"].items()}
    else:
        raise ValueError(f"Unsupported policy mechanism: {method}")
    fraction = 1 if method == "intake_ratio" else number(policy["purchase_to_intake"])
    if fraction > 1:
        raise ValueError("purchase_to_intake must lie between 0 and 1")
    mapping = policy["intake_mapping"]
    if not mapping or len(set(mapping.values())) != len(mapping):
        raise ValueError("Supply unique exposure fields for the mapped categories")
    delta = np.zeros(len(pop))
    for category, field in mapping.items():
        intake = column(pop,field)
        if np.any(intake < 0):
            raise ValueError("Negative baseline intake")
        delta += intake * (ratios[category]-1) * fraction
    dose = number(risk["per_unit"])
    hr = number(risk["relative_hazard"])
    if dose == 0 or hr == 0:
        raise ValueError("Dose and relative hazard must be positive")
    return np.exp(np.log(hr)*delta/dose)


def summarize_economics(annual_file, config, policy):
    with annual_file.open() as f:
        rows = list(csv.DictReader(f))
    base, treated = ([r for r in rows if r["scenario"] == arm] for arm in ("baseline", "policy"))
    if len(base) != config["years"] or len(treated) != config["years"]:
        raise ValueError("Incomplete annual output")

    def total(arm, field):
        return math.fsum(float(r[field]) for r in arm)

    threshold = policy["wtp_per_qaly"]
    q = total(treated, "qalys") - total(base, "qalys")
    medical = total(treated, "medical_cost") - total(base, "medical_cost")
    implementation = total(treated, "policy_cost") - total(base, "policy_cost")
    cost = medical + implementation
    nmb = q * threshold - cost
    if nmb == 0:
        decision = "indifferent"
    elif q > 0 and cost < 0:
        decision = "dominant"
    elif q < 0 and cost > 0:
        decision = "dominated"
    else:
        decision = "cost_effective_at_threshold" if nmb > 0 else "not_cost_effective_at_threshold"
    result = dict(years=config["years"], currency=config["currency"], price_year=config["price_year"],
                  incremental_qaly=q, incremental_medical_cost=medical,
                  policy_implementation_cost=implementation, incremental_total_cost=cost,
                  icer=cost / q if cost > 0 and q > 0 else None, wtp_per_qaly=threshold,
                  incremental_net_monetary_benefit=nmb, decision=decision,
                  decision_scope=config["economic_decision_scope"])
    output = annual_file.parent / "economic_results.json"
    output.write_text(json.dumps([result], indent=2, allow_nan=False) + "\n")
