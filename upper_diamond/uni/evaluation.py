"""Quantized incremental evaluation of registered moves, pass-branch and draw decisions."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from . import features

WEIGHTS=Path(__file__).resolve().parent/'weights'


def sigmoid(a):
    return 1/(1+np.exp(-np.clip(a,-25.,25.)))


class Network:
    def __init__(self,path,*,schema=features.SCHEMA,dimension=len(features.LABELS)):
        with np.load(path,allow_pickle=False) as f:
            assert str(f['schema'])==schema
            self.schema=schema
            self.k=int(f['count'])
            # Stack all first layers, and a logistic reference, in the same accumulator.
            self.w=np.concatenate([f[f'w{j}'] for j in range(self.k)],axis=1)
            self.b=np.concatenate([f[f'b{j}'] for j in range(self.k)])
            self.v=np.stack([f[f'v{j}'] for j in range(self.k)]).astype(np.float64)
            self.c=np.concatenate([f[f'c{j}'] for j in range(self.k)])
            self.linear=f['linear_w'].astype(np.float64)
            self.bias=float(f['linear_b'][0])
        assert self.w.dtype==np.int16 and self.b.dtype==np.int32
        assert self.w.shape[0]==dimension
        assert np.max(np.abs(self.w.astype(np.int32)))*len(self.w)+np.abs(self.b).max()<2**31

    def full(self,ids):
        ids=np.asarray(ids,dtype=np.int32)
        return self.b+self.w[ids].sum(axis=0,dtype=np.int32),self.bias+self.linear[ids].sum()

    def update(self,base,gone,add):
        x,l=base
        if gone:
            g=np.asarray(gone,dtype=np.int32)
            x=x-self.w[g].sum(axis=0,dtype=np.int32)
            l=l-self.linear[g].sum()
        a=np.asarray(add,dtype=np.int32)
        return x+self.w[a].sum(axis=0,dtype=np.int32),l+self.linear[a].sum()

    def predict(self,accumulators):
        raw,l=zip(*accumulators)
        hidden=np.clip(np.stack(raw),0,8192).reshape(len(raw),self.k,-1)
        pred=sigmoid((hidden*self.v).sum(axis=2)/8192+self.c).mean(axis=1)
        return pred,sigmoid(np.asarray(l))

    def candidates(self,s,rows):
        assert self.schema==features.SCHEMA
        base=self.full(features.base_features(s))
        return self.predict([self.update(base,*features.delta(s,a)) for a in rows])


@lru_cache(4)
def net(name):
    return Network(WEIGHTS/(name+'.npz'))


def evaluate(s,rows,trace):
    from . import league, sentry, third
    model=net('v2')
    nn,lr=model.candidates(s,rows)
    if s.stage in ('open','chase'):
        values=league.advice(s,rows,model,nn,lr,trace)
    else:
        values=third.advice(s,rows,model,nn,lr)
        if s.stage=='defend' and s.w in (2,3,4,5):
            values=sentry.rerank(s,rows,list(map(float,values)),trace)
    return list(map(float,values)),nn.tolist()
