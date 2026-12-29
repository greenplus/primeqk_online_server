"""Rank-trained evaluator and public one-draw recovery. No policy identity of the rival."""

from time import perf_counter
from upper_diamond.master_budget import CURRENT,check
from upper_diamond.kuroshio.current import augment
from . import tactics,improve,belief


def redraw(s):
    """The opponent just beat our lead. Protect a free exit unless there are live outs."""
    if not s.can_draw or sum(s.h)+1<s.w or s.w not in (2,3,4,5,6,7,8,9,10,11):
        return False
    pool=s.pool if s.q[0] is None else tuple(int(i==s.q[0]) for i in range(14))
    mass=sum(pool)
    exits=0
    replies=0
    for k,weight in enumerate(pool):
        if not weight:continue
        check()
        after=augment(s.h,k)
        peak=s.book.strongest(after,s.w,s.x)
        if not peak:continue
        replies+=weight
        if next(s.book.sets(after,s.w,s.x),None):
            exits+=weight
    if s.q[0] is not None:return bool(exits)
    if s.w==3 and s.n<=7 and s.x>=tactics.KQK:
        return bool(exits) or replies>=.06*mass
    return exits>=.13*mass or (s.n<=4 and replies>=.25*mass)


def lead_values(s,rows,nn,lr):
    # Rank predictions are strongest in supported regions. Use explicit free and
    # counter branches to regularise rare or over-confident aggressive actions.
    pred=nn*.83+lr*.17
    scores=improve.opening(s,rows,pred,.085)
    for i,a in enumerate(rows):
        m=a.move
        if a.kind=='Dual':
            if a.backup.value>=tactics.TRUMPS.get(m.size,10**30):
                scores[i]=max(scores[i],.912+.055*a.cover)
            elif a.cover<.50 and m.size in (4,5):scores[i]-=.036
        if a.kind=='Direct' and a.safe>.96 and m.size in (2,3,4,5,6):
            scores[i]=max(scores[i],.92)
        if a.kind=='Relay' and m.size==2 and a.backup.value>=1313:
            scores[i]=max(scores[i],.945)
        if a.kind=='Flip':
            scores[i]=.73 if s.pool[1]+s.pool[0]>=5 else .865
    return scores


def attack(s,rows,model,nn,lr):
    scores=lead_values(s,rows,nn,lr)
    if not s.can_draw:return scores
    draw=next((i for i,a in enumerate(rows) if a.kind=='Draw'),None)
    if draw is None:return scores
    current=max((v for a,v in zip(rows,scores) if a.move),default=0.)
    if current>=.91:
        scores[draw]=min(scores[draw],.85)
        return scores
    if current<.32:
        scores[draw]=max(scores[draw],.66)
        return scores
    stop=min(CURRENT.get().search_deadline-.65,perf_counter()+2.4)
    weights=s.pool if s.q[0] is None else tuple(int(i==s.q[0]) for i in range(14))
    full=remaining=sum(weights)
    acc=0.
    for rank in (0,13,11,12,10,1,3,9,7,5,2,8,6,4):
        k=weights[rank]
        if not k:continue
        if perf_counter()>stop:return scores
        check()
        after=improve.after_draw(s,rank)
        if s.book.tail(after.h):
            v=1.
        else:
            after_rows=tactics.attack(after)
            v=tactics.draw_weight(after.h,after.n)-.065
            if after_rows:
                pred,linear=model.candidates(after,after_rows)
                v=max(v,max(lead_values(after,after_rows,pred,linear)))
        acc+=k*v
        remaining-=k
        if (acc+remaining)/full<current:
            scores[draw]=(acc+remaining)/full-.01
            return scores
    scores[draw]=acc/full-.007
    return scores


def advice(s,rows,model,nn,lr):
    if s.stage=='open':
        return attack(s,rows,model,nn,lr)
    policy=.80*nn+.20*lr
    if s.stage=='chase':
        scores=improve.chase(rows,policy)
        for i,a in enumerate(rows):
            if a.kind=='Cut':scores[i]=.0
            if a.kind=='Draw':scores[i]=max(.515,scores[i])
            if a.kind in ('Direct','Dual') and a.safe>=.93:
                scores[i]=max(.845,scores[i])
        return scores
    values=improve.defensive(s,rows,policy)
    if s.w in (2,3,4,5):
        neither,free,guard,both=belief.predict(s)
        top=max((a.move.value for a in rows if a.move),default=0)
        for i,a in enumerate(rows):
            if a.kind=='Refill' and s.w==3 and not s.can_draw:
                if top<tactics.KQK and s.x<50000:
                    values[i]+=.20*guard-.25*free
                if s.n==9 and s.x<50000:values[i]+=.04*guard
            if s.w==3 and a.move and a.move.value>=tactics.KKJ and not a.free:
                values[i]=max(.835,values[i])
            if s.w in (4,5) and a.move and not a.free and a.move.value==top and s.x>=tactics.GATES[s.w]:
                values[i]=max(values[i],.315+(not s.can_draw)*.06)
    return values
