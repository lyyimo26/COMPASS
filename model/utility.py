import numpy as np


def validate_utility(spec, events):
    if spec.get('instrument') != 'EQ-5D-3L' or spec.get('value_set') != 'US':
        raise ValueError('Use a consistent EQ-5D-3L US value set')
    ages = np.asarray(spec['lower_age'], float)
    for key in ('norm', 'reference_burden'):
        v = np.asarray(spec[key], float)
        if v.shape != ages.shape or np.any(~np.isfinite(v)):
            raise ValueError('Invalid utility age schedule')
    if not len(ages) or np.any(~np.isfinite(ages)) or np.any(np.diff(ages) <= 0):
        raise ValueError('Invalid utility age boundaries')
    if set(spec['unsupported']) - set(events):
        raise ValueError('Unknown unsupported utility endpoint')
    used = []
    for group in spec['groups']:
        for event, record in group['effects'].items():
            if event not in events or event in used:
                raise ValueError('Unknown or duplicate utility endpoint')
            used.append(event)
            if not record.get('source') or not np.isfinite(record['coefficient']) or record['coefficient'] > 0:
                raise ValueError('Supply a sourced nonpositive utility coefficient')
    if set(used) | set(spec['unsupported']) != set(events):
        raise ValueError('Every clinical endpoint needs an explicit utility mapping')
    if set(used) & set(spec['unsupported']):
        raise ValueError('An endpoint cannot be both priced and unsupported')
    dm = spec['diabetes']
    if not dm.get('source') or not np.isfinite(dm['coefficient']) or dm['coefficient'] > 0:
        raise ValueError('Invalid diabetes utility effect')
    if not spec.get('limitations') or spec['lower_bound'] >= spec['upper_bound']:
        raise ValueError('Register utility assumptions and bounds')


def utility_integral(spec, events, age, startdm, onset_time, living, history,
                     current, event_times):
    n = len(age)
    if event_times is None:
        raise ValueError('Event-time utility requires sequential_competing ordering')
    ages = np.asarray(spec['lower_age'])
    j = np.searchsorted(ages, age, side='right') - 1
    if np.any(j < 0):
        raise ValueError('Utility age below evidence schedule')
    baseline = np.asarray(spec['norm'])[j] + np.asarray(spec['reference_burden'])[j]
    dm_time = np.where(startdm, 0., onset_time)
    index = {event: k for k, event in enumerate(events)}
    times = {event: np.where(history[:, index[event]], 0.,
             np.where(current[:, index[event]], event_times[:, index[event]], np.inf))
             for group in spec['groups'] for event in group['effects']}
    integral = baseline * living + spec['diabetes']['coefficient'] * np.maximum(0.,living-dm_time)
    initial = baseline + spec['diabetes']['coefficient'] * (dm_time == 0)
    final = baseline + spec['diabetes']['coefficient'] * (dm_time < living)
    for group in spec['groups']:
        end = living.copy()
        for event,record in sorted(group['effects'].items(),key=lambda item:item[1]['coefficient']):
            integral += record['coefficient'] * np.maximum(0.,end-times[event])
            end = np.minimum(end,times[event])
        initial += np.minimum.reduce([r['coefficient']*(times[e] == 0) for e,r in group['effects'].items()])
        final += np.minimum.reduce([r['coefficient']*(times[e] < living) for e,r in group['effects'].items()])
    cross=(living>0)&((initial>spec['upper_bound'])|(final<spec['lower_bound']))
    if not np.any(cross):
        return integral,np.divide(integral,living,out=np.zeros(n),where=living>0)
    baseline=baseline[cross];dm_time=dm_time[cross];span=living[cross]
    times={e:t[cross] for e,t in times.items()}
    n_cross=int(cross.sum())
    knots = np.column_stack([np.zeros(n_cross), span, dm_time, *times.values()])
    knots = np.sort(np.minimum(knots, span[:, None]), axis=1)
    widths = np.diff(knots, axis=1)
    mid = (knots[:, 1:] + knots[:, :-1]) / 2
    values = baseline[:, None] + spec['diabetes']['coefficient'] * (mid >= dm_time[:, None])
    for group in spec['groups']:
        effects = [record['coefficient'] * (mid >= times[event][:, None])
                   for event, record in group['effects'].items()]
        values += np.minimum.reduce(effects)
    clipped = np.clip(values, spec['lower_bound'], spec['upper_bound'])
    integral[cross] = (clipped * widths).sum(axis=1)
    average = np.divide(integral, living, out=np.zeros(n), where=living > 0)
    return integral, average
