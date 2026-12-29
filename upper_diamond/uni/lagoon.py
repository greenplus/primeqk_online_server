"""Paired win changes for registered responses. No private game state."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
from .four import ARMS,CONTEXT,MOVE,FIELDS

N=len(ARMS)
C=len(CONTEXT)
A=len(MOVE)
O=CONTEXT.index('own_0')
P=MOVE.index('paid_0')
U=14*4
D=C+A+U
VALUE_SCALE=256
WEIGHT_SCALE=8192
SCHEMA='four-incremental-1'


def split(x):
    x=np.asarray(x,dtype=np.float64).reshape(-1,len(FIELDS))
    return x[:,:C],x[:,C:].reshape(len(x),N,A)


def expand(x):
    """Expand the remaining rank counts for scoring with the fitted trees."""
    shared,action=split(x)
    n=len(shared)
    h=shared[:,None,O:O+14]
    cost=action[:,:,P:P+14]
    rem=h-cost
    assert rem.min()>=0 and rem.max()<=4
    unary=(rem[:,:,:,None]>np.arange(4)).reshape(n,N,U)
    return np.concatenate((np.broadcast_to(shared[:,None,:],(n,N,C)),action,unary),axis=2)


def pack(x,offset,mult):
    return np.rint(np.clip((x-offset)*mult,-3.,3.)*VALUE_SCALE).astype(np.int32)


def matrix(z):
    w=np.array(z['w'],dtype=np.int16).astype(np.int32)
    b=np.array(z['b'],dtype=np.int32)
    assert len(w)==D and np.max(np.abs(w))*3.*VALUE_SCALE*D+np.max(np.abs(b))<2**31
    return (w,b,np.asarray(z['v']),np.asarray(z['c']),
            np.asarray(z['offset']),np.asarray(z['mult']))


def accumulators(weights,x):
    """Represent each rank count by up to four active units, removing paid cards."""
    w,b,_,_,offset,mult=weights
    common,action=split(x)
    assert len(common)==1
    hand=common[0,O:O+14].astype(int)
    costs=action[0,:,P:P+14].astype(int)
    assert (hand>=costs).all() and hand.max()<=4
    boards=pack(common[0],offset[:C],mult[:C])
    common_sum=b+boards@w[:C]
    units=w[C+A:].reshape(14,4,-1)
    # Same complete hand across the options. Only subtract units in a paid suffix.
    for rank,count in enumerate(hand):
        if count:
            common_sum+=VALUE_SCALE*units[rank,:count].sum(axis=0,dtype=np.int32)
    actions=pack(action[0],offset[C:C+A],mult[C:C+A])
    value=actions@w[C:C+A]+common_sum
    for i,pay in enumerate(costs):
        for rank in np.nonzero(pay)[0]:
            stop=hand[rank]
            value[i]-=VALUE_SCALE*units[rank,stop-pay[rank]:stop].sum(axis=0,dtype=np.int32)
    return value


def output(weights,acc):
    _,_,v,c,_,_=weights
    hidden=np.clip(acc.astype(np.float64)/(VALUE_SCALE*WEIGHT_SCALE),0.,1.)
    return (hidden@v+c).reshape(acc.shape[:-1])


def tree_value(model,x):
    value=model['center']
    for node in model['trees']:
        while isinstance(node,list):
            j,cut,lo,hi=node
            node=lo if x[j]<=cut else hi
        value+=node
    return value


@lru_cache(6)
def model(name):
    spec=json.loads((Path(__file__).parent/'weights'/(name+'.json')).read_bytes())
    assert tuple(spec['fields'])==FIELDS and spec['schema']==SCHEMA
    return spec,[matrix(z) for z in spec.get('nets',[])]


def predict(spec,nets,x):
    """Runtime uses the same integer network as the held-out evaluator."""
    components=[]
    if nets:
        components.append(np.mean([output(net,accumulators(net,x)) for net in nets],axis=0))
    if 'forest' in spec:
        z=expand(x)[0]
        components.append(np.asarray([tree_value(spec['forest'],row) for row in z]))
    if 'linear' in spec:
        z=expand(x)[0]
        linear=spec['linear']
        components.append(z@linear['coef']+linear['bias'])
    return np.asarray(spec['weights'])@np.stack(components)


def infer(mode,x):
    spec,nets=model(mode)
    if spec.get('gate'):
        from . import estuary
        return estuary.infer(spec,x,nets)
    v=predict(spec,nets,x)
    i=int(np.argmax(v))
    keep=bool(v[i]<=spec['margin'])
    return (None if keep else i),dict(delta=[round(float(t),5) for t in v],
                 best_reply=ARMS[i],threshold=spec['margin'],value=round(float(v[i]),5))
