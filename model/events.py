import numpy as np

CVD = ('mi', 'stroke', 'angina', 'revasc', 'chf')
PERSISTENT = {'microalbuminuria', 'macroalbuminuria', 'egfr_60', 'egfr_30',
              'dialysis', 'amputation', 'blindness'}
ONCE = {'angina', 'chf', 'laser_retina', 'neurop'}


def hazard(p):
    return -np.log1p(-np.minimum(p, 1-1e-15))


SPECIAL = {"intercept", "log_shape", "log_shape_accord", "gompertz_shape"}
EVENTS = ["mi", "stroke", "angina", "revasc", "chf", "microalbuminuria",
          "macroalbuminuria", "egfr_60", "egfr_30", "dialysis", "neurop", "ulcer",
          "amputation", "laser_retina", "blindness", "hypoglycemia_any", "hypoglycemia_medical"]


def probability(eq, f, a, b):
    c = eq["coefficients"]
    n = len(f["age_entry"])
    lp = np.full(n, c["intercept"], dtype=float)
    for k, v in c.items():
        if k not in SPECIAL:
            lp += v * f[k]
    a = np.broadcast_to(a, (n,))
    b = np.broadcast_to(b, (n,))
    if eq["kind"] == "logistic":
        with np.errstate(over="ignore"):
            return 1 / (1 + np.exp(-lp))
    if eq["kind"] == "weibull":
        rho = np.exp(c["log_shape"] + c.get("log_shape_accord", 0) * f["accord"])
        delta = b ** rho - a ** rho
        positive = a > 0
        start = a[positive]
        shape = rho[positive]
        delta[positive] = start ** shape * np.expm1(shape * np.log1p((b[positive] - start) / start))
        h = np.exp(lp) * delta
    elif eq["kind"] == "gompertz":
        g = c["gompertz_shape"]
        h = np.exp(lp + g * a) * np.expm1(g * (b - a)) / g if abs(g) > 1e-12 else np.exp(lp) * (b - a)
    else:
        raise ValueError("Unknown risk equation")
    if np.any(~np.isfinite(h)) or np.any(h < 0):
        raise ValueError("Invalid integrated hazard")
    return -np.expm1(-h)


def window_events(pack, f, history, counts, startalive, startdm, new, draws, a, l0, ld):
    ev = EVENTS
    ix = {e: i for i, e in enumerate(ev)}
    current = np.zeros_like(history); times = np.full(history.shape, np.inf)
    for e in ev:
        if e == 'hypoglycemia_any':
            continue
        j = ix[e]
        eligible = startalive & (startdm | new)
        if e in PERSISTENT:
            eligible &= ~history[:,j]
        if e in ONCE:
            eligible &= counts[:,j] == 0
        if e == 'macroalbuminuria': eligible &= history[:,ix['microalbuminuria']]
        if e == 'egfr_30': eligible &= history[:,ix['egfr_60']]
        origin = np.where(new, 0., a)
        hp = hazard(probability(pack['equations'][e], f, origin, origin+ld))
        threshold = -np.log1p(-draws[:,j])
        occurred = eligible & (threshold < hp)
        times[occurred,j] = l0[occurred]+ld[occurred]*threshold[occurred]/hp[occurred]
        current[:,j] = occurred
    return current, times


def resolve_ordering(pack, f, history, counts, startalive, startdm, new, draws,
                     a, l0, death, y, age0):
    ev = EVENTS
    cv = [ev.index(e) for e in CVD]
    ld = np.zeros_like(l0)
    fn = {**f, **{'current_'+e:np.zeros(len(ld)) for e in CVD}}
    has_history = history[:,cv].any(axis=1)

    def baseline_probability(length):
        p0 = probability(pack['equations']['death_no_cvd'], fn, age0+y-length, age0+y)
        ph = probability(pack['equations']['death_history_cvd'], fn, age0+y-length, age0+y)
        out = np.where(has_history, ph, p0)
        return out

    span = np.where(new,1-l0,np.where(startdm,1.,0.))
    basal = baseline_probability(span)
    hb = hazard(basal)
    clock = np.divide(-np.log1p(-draws[:,19])*span,hb,
                      out=np.full(len(ld),np.inf),where=hb>0)
    eligible_dm = startalive & (startdm | new)
    ld = np.where(eligible_dm,np.minimum(span,clock),0.)
    death[eligible_dm] = clock[eligible_dm] < span[eligible_dm]
    current, times = window_events(pack, fn, history, counts, startalive, startdm,
                                   new, draws, a, l0, span)
    first = np.min(times[:,cv],axis=1)
    for j,e in zip(cv,CVD):
        fn['current_'+e] = (current[:,j] & (times[:,j] == first)).astype(float)
    pc = probability(pack['equations']['death_current_cvd'],fn,0.,1.)
    full = baseline_probability(np.ones(len(ld)))
    extra_hazard = np.maximum(0.,hazard(pc)-hazard(full))
    mixed = ((np.floor(draws[:,19]*2147483647)+104729*
              np.floor(draws[:,17]*2147483647)) % 2147483646)+1
    acute_u = (mixed*16807 % 2147483647)/2147483647.
    wait = np.divide(-np.log1p(-acute_u),extra_hazard,
                     out=np.full(len(ld),np.inf),where=extra_hazard>0)
    acute_clock = np.maximum(first,l0)+wait
    acute_death = eligible_dm & (acute_clock < l0+ld)
    ld[acute_death] = acute_clock[acute_death]-l0[acute_death]
    death[acute_death] = True
    current &= times <= (l0+ld)[:,None]
    return current, death, l0, ld, np.where(current,times,np.inf)
