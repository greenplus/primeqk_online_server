"""Compare tactical alternatives to a reserved four-card return.

The anchor has zero advantage by definition. A different response is allowed
only if the estimated incremental gain exceeds the stored threshold.
"""
import numpy as np
from . import lagoon
from .four import ARMS

BASE=3
# Exclude rank-by-rank card identities from the delta features. Keep them as
# contextual fields in the common hand, to avoid memorizing ordered card sets.


def features(z):
    action=z[...,lagoon.C:lagoon.C+lagoon.P]
    pin=np.broadcast_to(action[...,BASE:BASE+1,:],action.shape)
    return np.concatenate((z[...,:lagoon.C],action,pin,action-pin),axis=-1)


def decide(values,margin):
    top=np.argmax(values,axis=-1)
    return np.where(values.max(axis=-1)>margin,top,BASE)


def correct(values):
    values=np.asarray(values).copy()
    values[...,BASE]=0.
    return values


def infer(spec,x,nets):
    z=lagoon.expand(x)[0]
    v=np.array([lagoon.tree_value(spec['advantage'],row) for row in features(z)])
    if 'ranking' in spec:
        other=lagoon.predict(spec['ranking'],nets,x)
        v=v*(1.-spec['blend'])+(other-other[BASE])*spec['blend']
    values=correct(v)
    i=int(decide(values,spec['switch_margin']))
    spec_gate=spec.get('hold')
    value=float(values[i])
    info=dict(delta=[round(float(t),6) for t in values],best_reply=ARMS[i],
              switch_margin=spec['switch_margin'],value=round(value,6))
    if spec_gate:
        from .estuary import infer as gate
        _,e=gate(spec_gate,x,[])
        info['base_gain']=e['value']
        info['value']=round(e['value']+value,6)
        info['threshold']=spec_gate['margin']
        if info['value']<=spec_gate['margin']:i=None
    return i,info
