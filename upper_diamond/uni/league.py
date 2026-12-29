"""Three targets learned on common openings. Always mix all heads at inference."""
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
import numpy as np
from . import features, curriculum
from .evaluation import sigmoid

GROUPS=('Manta','Tako','Orca')
LABELS=features.LABELS+[f'aux{j}_{k}' for j in range(16) for k in range(5)]+[f'prediction{k}' for k in range(11)]
SCHEMA=sha256(repr((LABELS,GROUPS)).encode()).hexdigest()
OFFSET=.77


def prior(p):
    a=np.clip(p,.016,.984)
    return OFFSET*np.log(a/(1-a))


def auxiliary(extra,prob):
    assert len(extra)==16
    base=len(features.LABELS)
    return tuple(base+j*5+min(4,max(0,int(x*4+.5))) for j,x in enumerate(extra))+(
        base+80+min(10,max(0,int(prob*10+.5))),)


class Panel:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as f:
            assert str(f['schema'])==SCHEMA and float(f['offset'])==OFFSET
            self.k=int(f['count'])
            self.w=np.concatenate([f['w'+str(i)] for i in range(self.k)],axis=1)
            self.b=np.concatenate([f['b'+str(i)] for i in range(self.k)])
            self.v=np.stack([f['v'+str(i)] for i in range(self.k)]).astype(np.float64)
            self.c=np.stack([f['c'+str(i)] for i in range(self.k)]).astype(np.float64)
        assert self.w.shape[0]==len(LABELS) and self.w.dtype==np.int16
        assert self.v.shape[-1]==3 and self.b.dtype==np.int32
        assert int(np.abs(self.w.astype(np.int32)).max())*len(self.w)+np.abs(self.b).max()<2**31
    def rows(self,ids):
        return self.w[np.asarray(ids,dtype=np.int32)].sum(axis=0,dtype=np.int32)
    def full(self,ids):
        return self.b+self.rows(ids)
    def update(self,s,a,base,p):
        omit,add=features.delta(s,a)
        active=add+auxiliary(curriculum.extra(s,a),round(float(p),5))
        return base-self.rows(omit)+self.rows(active)
    def predict(self,acc,original):
        hidden=np.clip(np.stack(acc).reshape(len(acc),self.k,-1),0,8192)/8192.
        z=np.einsum('bkh,khd->bkd',hidden,self.v)+self.c+prior(np.asarray(original))[:,None,None]
        return sigmoid(z).mean(axis=1)
    def evaluate(self,s,rows,nn):
        base=self.full(features.base_features(s))
        return self.predict([self.update(s,a,base,p) for a,p in zip(rows,nn)],nn)


@lru_cache(1)
def net():
    return Panel(Path(__file__).resolve().parent/'weights'/'league.npz')


def mix(p,alpha=.17):
    return (1-alpha)*(p@np.asarray([.53,.30,.17]))+alpha*p.min(axis=1)


def advice(s,rows,model,nn,lr,trace=None):
    from . import third
    values=net().evaluate(s,rows,nn)
    regular=third.advice(s,rows,model,nn,lr)
    if trace is not None:
        trace['mixed']=mix(values,.31)
    return .48*mix(values,.31)+.52*np.asarray(regular)
