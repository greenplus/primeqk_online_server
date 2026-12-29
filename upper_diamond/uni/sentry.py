"""Conditional threat estimates from registered opening replies. No player IDs."""
from pathlib import Path
from functools import lru_cache
from bisect import bisect_right
from hashlib import sha256
from upper_diamond.opening_master import counts
from . import tactics
from .position import high,faces

# Strength breakpoints are strategic labels. A probe never becomes a declaration.
BANDS={2:(57,100,999,1213,1310,1312,1313),
       3:(1000,10000,50000,100000,130000,131011,131111,131213,131311,131312,131313),
       4:(1729,10000,100000,1000000,10**7,13*10**6,13101111,13111211,13121111,13131111),
       5:(10**5,10**6,10**7,10**8,10**9,13*10**8,1310111111,1312111111,1313111111)}
WIDTH=4
SCHEMA=sha256(repr(('conditional-exit-v1',BANDS,WIDTH)).encode()).hexdigest()


def vector(b,w,x,visible,n,last,h,candidate):
    """Numeric features from the field and the observer's own hand only."""
    v=counts(visible)
    xdigits=str(x)
    length=len(xdigits)
    table=b.tables[w].values
    order=bisect_right(table,x)
    rank=bisect_right(table,candidate)
    xband=bisect_right(BANDS[w],x)
    yband=bisect_right(BANDS[w],candidate)
    lead=xdigits[:2]
    values=[w,n,last,n-w,last-n-w,length-w,int(xdigits[0]),int(lead),int(xdigits[-1]),
        float(x<10**(2*w-1)),order/len(table),rank/len(table),(rank-order)/len(table),
        xband,yband,yband-xband,float(candidate==x),float(x<tactics.TRUMPS[w]),
        float(candidate>=tactics.TRUMPS[w]),float(x<tactics.GATES.get(w,1213)),
        float(candidate>tactics.GATES.get(w,1213)),sum(v[10:]),high(v),faces(v),v[11]+v[0],
        v[2]+v[3]+v[5]+v[7],v[1]+v[3]+v[7]+v[9],sum(h),high(h),faces(h),h[11]+h[0],
        max(0,2-h[13]-h[0]),high(v)+high(h),faces(v)+faces(h),v[11]+h[11]+v[0]+h[0],
        sum(h[10:])+sum(v[10:]),sum(h[i] for i in (1,3,7,9)),
        int(xdigits[0])==1 and int(lead)==13,last==12 and x<50000,
        min(v[5],v[7]),max(v[1:]),sum(bool(k) for k in v),n==w+1,
        0 if w!=3 else xband,0 if w!=3 else yband,0 if w!=4 else xband,
        0 if w!=4 else yband,0 if w!=5 else xband,0 if w!=5 else yband]
    return tuple(float(x) for x in values+list(v)+list(h))


@lru_cache(1)
def forest():
    import numpy as np
    with np.load(Path(__file__).parent/'weights'/'sentry.npz',allow_pickle=False) as f:
        assert str(f['schema'])==SCHEMA
        return f['roots'].tolist(),f['nodes'].tolist(),f['leaves'].tolist()


def walk(data,vector):
    roots,nodes,values=data
    prob=[0.,0.,0.,0.]
    for node in roots:
        while node>=0:
            which,limit,below,above=nodes[node]
            node=int(below if vector[int(which)]<=limit else above)
        v=values[-node-1]
        for j in range(WIDTH):prob[j]+=v[j]
    return tuple(x/len(roots) for x in prob)


def measure(s,rows):
    seen={}
    def risk(x):
        if x not in seen:
            f=vector(s.book,s.w,s.x,s.reserve,s.n,s.last,s.h,x)
            seen[x]=walk(forest(),f)
        return seen[x]
    # Estimate the free-field branch once. Higher plays cannot allow more
    # numerical counters, so enforce that monotonicity on the sampled thresholds.
    values={s.x}
    for a in rows:
        if a.move and not a.move.cut:values.add(a.move.value)
        if a.backup and not a.backup.cut:values.add(a.backup.value)
    guards={}
    last=1.
    for x in sorted(values):
        neither,free,guard,both=risk(x)
        last=min(last,guard+both)
        guards[x]=last
    _,free,only,both=risk(s.x)
    return free+both,only,guards


def rerank(s,rows,scores,trace=None):
    if s.stage!='defend' or s.w not in BANDS:return scores
    free,only,threats=measure(s,rows)
    if trace is not None:
        trace.update(exit=free,guard=threats)
    w=s.w
    low=s.x<tactics.GATES.get(w,1213)
    gate=tactics.TRUMPS[w]
    choices=list(map(float,scores))
    live=0.
    for i,a in enumerate(rows):
        m=a.move
        if not m:continue
        guard=0. if m.cut else threats[m.value]
        if a.backup:
            if a.backup.cut:guard=0.
            else:guard=min(guard,threats[a.backup.value])
        if m.cut or m.value>=gate and a.free and guard<.07:
            choices[i]=max(choices[i],.991 if a.free else .66+.24*a.quality)
        else:
            ready=1. if a.free else min(.90,.17+.71*a.quality)
            if a.backup:
                ready=max(ready,.91 if a.backup.value>=gate else .78)
            quality=(1.-guard)*ready
            rate=.53 if w==3 else .62
            choices[i]=(1-rate)*choices[i]+rate*quality
            if w==3:
                if m.value>=tactics.KKJ and guard<.15:
                    choices[i]=max(choices[i],.888 if a.free else .69)
                if a.backup:
                    choices[i]+=.10*free
                    if a.backup.value==tactics.KKJ and not a.free:choices[i]-=.16*threats[s.x]
            if w in (4,5) and not a.free and low and not a.backup:
                choices[i]-=.11*only
        live=max(live,choices[i])
    for i,a in enumerate(rows):
        if a.kind=='Draw':
            if live<.55:choices[i]=max(choices[i],.575)
            if live>.847:choices[i]=min(choices[i],.80)
        if a.kind=='Refill':
            if s.can_draw:choices[i]=-.1
            elif w in (2,4,5):
                # A pass loses to a free exit. A scoring reply can instead
                # expose the hand to a prepared counter.
                recovery=(1.-free)*(.67+.045*min(3,high(s.h)))
                if low and w in (4,5):recovery+=.14*only
                choices[i]=.21*choices[i]+.79*recovery
            else:
                choices[i]=.65*choices[i]+.35*(1.-free)*.36
    return choices
