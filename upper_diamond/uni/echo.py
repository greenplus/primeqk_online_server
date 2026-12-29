"""Smoothed distributions of registered reply thresholds after a short, low lead and a pass."""
from bisect import bisect_left,bisect_right
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
from upper_diamond.kuroshio import initiative as op

WIDTHS=tuple(range(1,12))
BANDS=(50000,131011,131311)
SCHEMA=sha256(repr(('pass_and_response_v1',WIDTHS,BANDS)).encode()).hexdigest()


def group(x):
    return bisect_right(BANDS,x)


def identity(b):
    return sha256(repr(tuple(tuple(b.tables[w].values) for w in WIDTHS)).encode()).hexdigest()


@lru_cache(1)
def model():
    m=json.loads((Path(__file__).parent/'weights'/'echo.json').read_bytes())
    assert m['schema']==SCHEMA
    return m


@lru_cache(2)
def verified(b):
    assert identity(b)==model()['templates']
    return True


def rate(b,data,g,w,v,equal=False):
    # Strength ranks in the existing book, not an expanded list of numbers.
    table=b.tables[w].values
    slot=(bisect_left if equal else bisect_right)(table,v)
    return data[str(w)][g][slot]


class Prior:
    """Use only the visible low opening and our own registered response."""
    def __init__(self,s):
        assert verified(s.book)
        self.s=s
        self.data=model()['tables']
        self.power=op.Replies(s.book,s.pool,s.n,s.q,92)
        self.memo={}
    def coverage(self,m,previous,back=None):
        if m.cut or back and back.cut:return 1.
        w=m.size
        if m.size>self.s.n+1:return 1.
        v=back.value if back else m.value
        g=group(previous)
        k=(w,v,bool(back),g)
        if k not in self.memo:
            uncond=self.power.coverage(m,back)
            cond=rate(self.s.book,self.data,g,w,v,bool(back))
            mix=model()['weight']
            self.memo[k]=(1-mix)*uncond+mix*cond
        return self.memo[k]
