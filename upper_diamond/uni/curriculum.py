"""Auxiliary features for the opening heads."""
from upper_diamond.opening_master import subtract
from upper_diamond.master_budget import check
from upper_diamond.kuroshio.current import augment
from . import features,tactics,belief


def extra(s,a):
    """Small strategic features not used in the original evaluator."""
    check()
    m=a.move
    lo=hi=0.
    before=features.level(s.x,s.w)
    spare=subtract(s.h,a.cost())
    outs=0
    legal=0
    w=m.size if m else s.w
    exit_key=0.
    if s.stage=='defend' and s.w in (2,3,4,5):
        _,lo,hi,dual=belief.predict(s)
        exit_key=dual
    if m and len(s.q)>0 and w in (2,3,4,5) and sum(spare)>=w and m.value<tactics.TRUMPS[w]:
        ranks=s.pool if s.q[0] is None else tuple(int(i==s.q[0]) for i in range(14))
        floor=max(m.value,tactics.TRUMPS[w]-1)
        for k,mass in enumerate(ranks):
            if not mass:continue
            h=augment(spare,k)
            if s.book.strongest(h,w,floor):
                legal+=mass
                if next(s.book.sets(h,w,floor),None):outs+=mass
        legal/=sum(ranks)
        outs/=sum(ranks)
    l=features.level(m.value,w) if m else 0
    # Public information only. No candidate for a random number is represented.
    return [round(v,5) for v in (lo,hi,exit_key,outs,legal,min(1,abs(before-l)/9),
        min(1,(spare[11]+spare[0])/3),min(1,spare[13]/2),min(1,spare[0]),
        min(1,(spare[5]+spare[7])/2),float(bool(m and m.size>sum(spare))),
        float(bool(m and m.value<tactics.GATES.get(w,0))),
        float(bool(m and m.value>=tactics.TRUMPS.get(w,10**40))),
        float(bool(a.backup and a.backup.value>=tactics.TRUMPS.get(w,10**40))),
        float(s.n==11-w),float(s.n==12-w))]
