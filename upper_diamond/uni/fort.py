"""Rank low opening offers by the chances of returning to the lead.

We estimate a public marginal for each possible next draw. An opposing
overcall may be too high to stop. Then the ability to defend the next lead
matters, especially if the remaining cards support a registered finish.
"""
from bisect import bisect_left
from upper_diamond.kuroshio.initiative import Replies
from upper_diamond.kuroshio.current import augment
from upper_diamond.move_safety import special_exposed
from upper_diamond.master_budget import check
from .tactics import GATES
from .position import Choice,high,faces
from . import inlet


def offers(s):
    power=Replies(s.book,s.pool,s.n,s.q,96)
    for w in (4,5):
        for i,(m,left) in enumerate(s.book.options(s.h,w,remainder=True)):
            if i%16==0:check()
            if (m.used_count!=w or m.value>=GATES[w] or sum(left)<=w
                or special_exposed(m) or not s.book.tail(left)):continue
            follow=next(s.book.sets(left,w,m.value),None)
            back=follow[0] if follow else None
            safe=power.coverage(m)
            cover=power.coverage(m,back)
            guard=back if back and len(follow)>1 else None
            c=Choice('Dual' if guard else 'Offer',cover,m,guard,True,bool(guard),safe,cover,1.)
            value=.64*cover+.15*safe+.085*min(2,high(left))+.041*min(5,faces(left))+.095*(w==4)
            yield value,c,left


def support(s,left,w,power):
    # The upper limit for the next attack is determined by their remaining hand.
    weights=(.03,.085,.06,.20,.25,.25,.10,.025)
    extent=min(len(weights),13-w,sum(left)+1)
    denom=sum(weights[:extent])
    def beating(m,r):
        if not m:return 0.
        if m.cut:return 1.
        vals=power.power(r)
        return bisect_left(vals,m.value)/len(vals)
    score=0.
    for k,n in enumerate(s.pool):
        if not n:continue
        check()
        h=augment(left,k)
        value=0.
        for r in range(1,extent+1):
            block=beating(s.book.strongest(h,r),r)
            plan=next(s.book.sets(h,r,limit=60),None)
            ready=beating(plan[0],r) if plan else 0.
            value+=weights[r-1]*(.35*block+.65*ready)
        score+=n*(value/denom+.08*bool(s.book.tail(h)))
    return score/sum(s.pool)


def choose(s,options,initial,mode):
    assert s.turn==0 and s.n==11 and not s.w and not s.reverse and all(x is None for x in s.q)
    rows=sorted(offers(s),key=lambda t:-t[0])
    if not rows:return
    if mode=='fend':
        # Compare both widths using the value of the return and remaining high ranks.
        return rows[0][1]
    if mode=='helm':
        alts=[c for c in options if c.move and c.move.size!=3 and c.kind in ('Direct','Dual','Relay')]
        firm=max(alts,key=inlet.score,default=None)
        if firm and inlet.score(firm)>=.61:return firm
        if rows[0][1].cover<.36:
            pickup=next((c for c in options if c.kind in ('Cut','Draw')),None)
            if pickup:return pickup
    elif mode!='scope':raise KeyError(mode)
    # Share the hypothetical opponents and draw law across all candidates.
    table={r:Replies(s.book,s.pool,12-r,s.q,64) for r in (4,5)}
    best=None
    for value,c,h in rows[:12]:
        w=c.move.size
        rest=support(s,h,w,table[w])
        rank=.46*value+.32*c.cover+1.6*rest*(1.-c.cover)
        if not best or rank>best[0]:best=(rank,c)
    return best[1]
