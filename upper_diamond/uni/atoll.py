"""Public features for the decision to defend an opening five or retain the refill."""
from pathlib import Path
from functools import lru_cache
from bisect import bisect_right
import json
from .position import high,faces
from . import sentry,lagoon
from upper_diamond.opening_master import counts,subtract
from upper_diamond.tamago_moves import kkj_gap

SCHEMA='atoll-5-v1'
COLUMNS=('opponent','drew','they_drew','field_digits','field_rank','field_low','played_high',
    'played_faces','played_j','my_high','my_faces','my_j','my_57','my_gap','their_materials',
    'refill_value','free_pressure','guard_pressure','primary_height','height','rank','ready',
    'cost','backup','backup_ready','backup_rank','opposition','backup_risk','pressure_gap',
    'used_high','used_faces','remaining','remaining_high','remaining_faces','remaining_j',
    'remaining_cut','spare_gap','is_primary','is_high')
COLUMNS+=tuple(f'{key}_{i}' for key in ('mine','visible','spent') for i in range(14))


def inputs(s,all_actions,prior):
    assert s.turn==1 and s.w==5
    h=s.h
    visible=counts(s.reserve)
    table=s.book.tables[5].values
    rank=lambda n:bisect_right(table,n)/len(table)
    power,_,risks=sentry.measure(s,list(all_actions.values()))
    common=[s.n,s.drawn,s.last==12,len(str(s.x)),rank(s.x),s.x<100000,
            high(visible),faces(visible),visible[11],high(h),faces(h),h[11],
            min(h[5],h[7]),kkj_gap(h),s.last-s.n-5,prior,power,risks[s.x],
            rank(all_actions['main'].move.value)]
    out={}
    for key,a in all_actions.items():
        m=a.move
        rem=subtract(h,m.need)
        back=a.backup
        threat=risks[m.value]
        guard=min(threat,risks[back.value]) if back else threat
        values=[*common,len(str(m.value)),rank(m.value),bool(s.book.tail(rem)),m.used_count,
                bool(back),bool(back and s.book.tail(subtract(rem,back.need))),rank(back.value) if back else 0.,
                threat,guard,power-guard,high(m.need),faces(m.need),sum(rem),high(rem),faces(rem),rem[11],
                min(rem[5],rem[7]),kkj_gap(rem),m==all_actions['main'].move,m==all_actions['high'].move,
                *h,*visible,*m.need]
        assert len(values)==len(COLUMNS)
        out[key]=[round(float(x),6) for x in values]
    return out


@lru_cache(8)
def model(name):
    spec=json.loads((Path(__file__).parent/'weights'/(name+'.json')).read_bytes())
    assert spec['schema']==SCHEMA and tuple(spec['columns'])==COLUMNS
    return spec


def evaluate(spec,x):
    vals=[]
    for key in spec['arms']:
        score=sum(a*lagoon.tree_value(tree,x[key]) for tree,a in zip(spec['trees'],spec['weights'],strict=True))
        vals.append(score)
    i=max(range(len(vals)),key=vals.__getitem__)
    return (spec['arms'][i] if vals[i]>spec['threshold'] else None),dict(
        value=round(vals[i],6),threshold=spec['threshold'],best_reply=spec['arms'][i],
        delta=[round(a,6) for a in vals])
