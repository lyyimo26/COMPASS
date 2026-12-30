import numpy as np

from .events import EVENTS, resolve_ordering
from .utility import utility_integral


def simulate(config, people, pack, utility, policy, ratio, scenario, seed):
    n = len(people)
    age0 = people["age"]
    names = ("bmi", "hba1c", "sbp", "ldl", "hdl", "ln_trig", "creatinine", "smoker", "college", "female")
    f = {key: people[key].copy() for key in names}
    f.update(black=np.zeros(n), hispanic=np.zeros(n), other_race=np.ones(n),
             accord=np.zeros(n), diabetes_duration_entry=np.zeros(n), age_entry=age0.copy())
    alive = np.ones(n, bool)
    dm = np.zeros(n, bool)
    origin = np.zeros(n)
    history = np.zeros((n, len(EVENTS)), bool)
    counts = np.zeros_like(history, dtype=int)
    last = history.copy()
    policy_arm = scenario == "policy"
    seeds = np.random.default_rng(seed).integers(1, 2147483647, (n, 20), dtype=np.int64)
    rates = config["incidence_age_rates"]
    mortality = {sex: np.array([table[str(k)] for k in range(20, 100, 5)])
                 for sex, table in config["mortality_rates"].items()}
    annual = []
    for y in range(1, config["years"] + 1):
        seeds = (seeds * 16807) % 2147483647
        draws = seeds / 2147483647.
        f["age_event"] = age0 + y
        f["study_angina"] = (counts[:, EVENTS.index("angina")] > 0).astype(float)
        for j, event in enumerate(EVENTS):
            f["history_" + event] = history[:, j].astype(float)
        for event in ("mi", "angina"):
            f["last_year_" + event] = last[:, EVENTS.index(event)].astype(float)
        age = age0 + y - .5
        idx = np.clip(np.floor((age - 20) / 5).astype(int), 0, 15)
        mu = np.where(f["female"], mortality["female"][idx], mortality["male"][idx])
        group = np.searchsorted(rates["lower_age"], age, side="right") - 1
        lam = np.asarray(rates["annual_hazard"], float)[group]
        if policy_arm and y <= policy["effect_years"]:
            lam *= ratio
        td = np.divide(-np.log(draws[:, 18]), mu, out=np.full(n, np.inf), where=mu > 0)
        to = np.divide(-np.log(draws[:, 17]), lam, out=np.full(n, np.inf), where=lam > 0)
        at_risk = alive & ~dm
        death = at_risk & (td < to) & (td < 1)
        new = at_risk & (to < td) & (to < 1)
        l0 = np.where(at_risk, np.minimum(np.minimum(td, to), 1.), 0.)
        elapsed = np.maximum(0, y - 1 - origin)
        origin[new] = y - 1 + to[new]
        f["age_entry"][new] = age0[new] + origin[new]
        last, death, l0, ld, times = resolve_ordering(
            pack, f, history, counts, alive, dm, new, draws, elapsed, l0, death, y, age0)
        qalys, _ = utility_integral(utility, EVENTS, age, dm, np.where(new, l0, np.inf),
                                    l0 + ld, history, last, times)
        dm |= new
        alive &= ~death
        history |= last
        counts += last
        discount = (1 + config["discount_cost"]) ** (y - .5)
        cost = policy["annual_cost"] / discount if policy_arm and y <= policy["cost_years"] else 0.
        if policy_arm and y == 1:
            cost += policy["startup_cost"]
        annual.append(dict(scenario=scenario, year=y, alive_end=int(alive.sum()),
                           t2dm_alive_end=int((alive & dm).sum()), incident_t2dm=int(new.sum()),
                           deaths=int(death.sum()), life_years=float((l0 + ld).sum()),
                           qalys=float((qalys / (1 + config["discount_qaly"]) ** (y - .5)).sum()),
                           medical_cost=float((config["annual_diabetes_cost"] * ld / discount).sum()),
                           policy_cost=cost))
    return annual
