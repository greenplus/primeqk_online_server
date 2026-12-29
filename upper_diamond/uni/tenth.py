"""Reclaim the lead with a hand that can still finish against a waiting opponent."""

from time import perf_counter
from upper_diamond.master_budget import CURRENT,check
from upper_diamond.kuroshio.current import augment
from upper_diamond.opening_master import subtract
from upper_diamond.move_safety import special_exposed
from . import tactics,echo,sentry
from .position import Choice,high

WIDTHS=(3,4,5,6,7,2,8,9,10,1,11)


def fits(s):
    return s.turn==1 and s.w==3 and s.x<50000 and s.n in (8,9)


class Next:
    def __init__(self,s,seconds=.65):
        self.s=s
        self.b=s.book
        self.stop=min(perf_counter()+seconds,CURRENT.get().search_deadline-.55)
        self.prior=echo.Prior(s)
        self.cache={}

    def opening(self,h,threshold):
        """A second threat must itself leave a usable exit if not answered."""
        if self.b.tail(h):return 1.
        key=(h,echo.group(threshold))
        if key in self.cache:return self.cache[key]
        v=.045
        for w in WIDTHS:
            if w>=sum(h):continue
            seq=next(self.b.sets(h,w),None)
            if not seq or special_exposed(seq[0]):continue
            m=seq[0]
            chance=self.prior.coverage(m,threshold)
            if w>=7 and w<=self.s.n+1:chance*=.94
            v=max(v,chance)
            if v>=.966:break
        self.cache[key]=v
        return v

    def draw(self,h,threshold):
        ranks=self.s.pool if self.s.q[0] is None else tuple(int(i==self.s.q[0]) for i in range(14))
        v=0.
        for i,k in enumerate(ranks):
            if not k:continue
            if perf_counter()>=self.stop:return None
            check()
            v+=k*self.opening(augment(h,i),threshold)
        return v/sum(ranks)


def line(s,rows):
    """A large numerical reply and a small reply can leave very different hands."""
    picks={a.move.need:a for a in rows if a.move}
    for j,(m,h) in enumerate(s.book.options(s.h,3,s.x,remainder=True)):
        if not sum(h) or m.need in picks:continue
        ready=bool(s.book.tail(h))
        if j>=36 and not ready:continue
        if j>=16 and m.value<50000 and not ready:continue
        picks[m.need]=Choice('Block' if ready else 'Contest',0.,m,free=ready)
    return list(picks.values())


def adjust(s,rows,best,d):
    """Price before a pass is observed. Never assume it is guaranteed."""
    if not s.drawn or not s.q or not fits(s):return best,d
    if not best.move and best.kind!='Refill':return best,d
    if best.move and best.free and best.move.value>=tactics.KQK:return best,d
    if (best.free or best.backup):return best,d
    late=Next(s)
    extra=line(s,rows)
    if not extra:return best,d
    free,only,guards=sentry.measure(s,extra)
    offers=[]
    for a in extra:
        m=a.move
        left=subtract(s.h,m.need)
        base=late.opening(left,m.value)
        if a.backup:
            base=max(base,late.prior.coverage(a.backup,m.value))
        offers.append([a,left,base,base])
    for record in sorted(offers,key=lambda row:-row[0].move.value):
        a,h,v,_=record
        if v<.78 and perf_counter()<late.stop:
            q=late.draw(h,a.move.value)
            if q is not None:record[3]=max(v,q-.052)
    choices={}
    for a,left,stays,chance in offers:
        m=a.move
        risk=guards[m.value]
        if a.backup:
            risk=min(risk,.39*risk+.61*guards[a.backup.value])
        value=(1.-risk)*(.068+.91*chance)
        if m.value>=tactics.KKJ:value+=.062
        if m.value<50000:value-=.097
        if a.backup and a.backup.value>=tactics.KKJ:value+=.045
        if a.free:value+=.018
        if a==best:value+=.027
        choices[a]=(value,chance,risk)
    refill=next((a for a in rows if a.kind=='Refill'),None)
    if refill:
        # A replenishment forfeits the lead immediately against a ready hand.
        value=(1.-free)*(.43+.057*min(high(s.h),3))+.17*only
        value*=.66
        if refill==best:value+=.019
        choices[refill]=(value,None,None)
    top=sorted(choices,key=lambda x:choices[x][0],reverse=True)
    winner=top[0]
    if winner==best:return best,d
    score,chance,risk=choices[winner]
    if (score<.17 or winner.kind=='Refill'):return best,d
    if not winner.move and not best.move:return best,d
    info=dict(exit=round(free,4))
    if chance is not None:info.update(next=round(chance,4),guard=round(risk,4))
    if len(top)>1:
        a=top[1]
        info.update(second=a.kind,width=3 if a.move else 0,value=round(choices[a][0],4))
    detail=dict(stage=s.stage,choices=len(top),score=round(score,4),echo=True,changed=True,explain=info,
                original=best.kind,original_width=3 if best.move else 0,**winner.brief())
    # Retain the network's value for a candidate that passed through the NNUE.
    # Extra replies are evaluated geometrically and have no such prediction.
    if winner in rows:
        from .evaluation import net
        detail['pred']=round(float(net('v2').candidates(s,[winner])[0][0]),5)
    return winner,detail


def continuation(s,rows,previous):
    """A pass actually occurred. Price the lead and one optional draw using its evidence."""
    late=Next(s,.50)
    vals=[]
    for a in rows:
        if a.kind=='Draw':
            v=late.draw(s.h,previous)
            vals.append(.31 if v is None else max(.27,v-.009))
        elif a.kind=='Cut':vals.append(.419)
        elif a.kind=='Flip':vals.append(.267)
        elif a.move:
            v=late.prior.coverage(a.move,previous,a.backup)
            if not a.free and not a.after:v*=.62
            vals.append(.83*v+.17*a.prior)
        else:vals.append(a.prior)
    return vals
