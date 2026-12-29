"""A prior over the two exits of the opening player, conditional on public evidence."""
from functools import lru_cache
from pathlib import Path
from upper_diamond.opening_master import counts


def vector(w,x,shown,n,last,h):
    visible=counts(shown)
    digits=str(x)
    length=len(digits)
    gain=length-w
    threshold={2:1213,3:50000,4:10000000,5:1000000000}[w]
    low=x<threshold
    draw=last==12
    first=int(digits[0])
    top=int(digits[:2])
    cheap=x<10**w
    faces=sum(h[10:])+h[0]
    kx=h[13]+h[0]
    exposed=sum(visible[10:])+visible[0]
    indicators=[low,draw,cheap,first==1,first>=5,first>=8,top in (10,11,12,13),
        top==13,top==12,top==11,top==10,n==last-w,n==w+1,
        visible[0]>0,visible[13]>0,visible[11]>0,exposed>=2,
        sum(visible[i] for i in (2,4,5,6,8,10,12))>=2,
        kx==0,kx>=2,kx>=3,h[0]>0,faces>=4,h[11]+h[0]==0,
        h[13]+visible[13]+h[0]+visible[0]>=4,draw and low,draw and cheap,
        draw and kx>=2,low and kx>=2,cheap and first>=5]
    indicators+= [gain==i for i in range(6)]+[bool(visible[i]) for i in range(14)]
    indicators+= [first==i for i in range(1,10)]
    # Main effects and width interactions. Visible counts are physical ranks.
    return [int(j==w) for j in range(2,6)]+[int(x) for x in indicators]+[
        int(j==w and x) for j in range(2,6) for x in indicators]


@lru_cache(2)
def model(name='exit'):
    import json
    return json.loads((Path(__file__).parent/'weights'/f'{name}.json').read_bytes())


def predict(s):
    from math import exp
    f=vector(s.w,s.x,s.reserve,s.n,s.last,s.h)
    z=model()
    assert len(f)==len(z['weights'])
    raw=z['bias'].copy()
    for i,used in enumerate(f):
        if used:
            for k,v in enumerate(z['weights'][i]):raw[k]+=v
    p=[exp(min(40,max(-40,x))) for x in raw]
    t=sum(p)
    # none, free only, counter only, both
    return [v/t for v in p]
