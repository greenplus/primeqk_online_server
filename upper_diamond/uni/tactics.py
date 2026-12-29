"""Candidate generation from the common move book, independent strategic priors."""

from upper_diamond.kuroshio import initiative as op
from .moves import natural
from upper_diamond.master_budget import check
from upper_diamond.move_safety import special_exposed
from upper_diamond.opening_master import subtract

from .position import Choice, high, faces, shortlist

KKJ=131311
KQK=131213
GATES={3:50000,4:10**7,5:10**9}
TRUMPS={2:1312,3:KKJ,4:13111211,5:10**9}


def clamp(x):
    return max(.005,min(.995,x))


def draw_weight(h,n):
    """An alternative to forcing a weak opening. No card order or guesses."""
    k=min(4,high(h))
    base=(.53,.61,.735,.83,.895) if n<20 else (.275,.37,.50,.62,.735)
    return clamp(base[k]+.027*h[0]+.01*(sum(h[10:13])-2))


def bait(m,left,n):
    """A small play with a free exit can tempt a player to take a penalty."""
    w=m.size
    return n==11 and w in GATES and m.value<GATES[w] and sum(left)>w and m.used_count==w


def score_ready(m,free,s,n,invite):
    w=m.size
    v=s*(1.0-(.08 if 7<=w<=11 and n<16 else .012))+(.09 if n<16 else .05)*(1.-s)
    if w>n+1:v=.998
    if w==1 and not m.cut:v*=.5
    if invite:v=max(v,{3:.655,4:.70,5:.76}[w]+.16*s)
    return v


def attack(state):
    b,h,n=state.book,state.h,state.n
    power=op.Replies(b,state.pool,n,state.q,96)
    wide=None
    rows=[]
    for w in [5,4,3,2,6,7,8,9,10,11,12,1]:
        if w>sum(h) or w not in b.tables:continue
        categories=set()
        for m,left in b.options(h,w,remainder=True):
            if not sum(left):return [Choice('End',1.,m,free=True,safe=1.)]
            if special_exposed(m) or m.cut:continue
            invite=bait(m,left,n) and state.turn==0
            key=(invite,bool(m.need[0]),bool(m.need[13]))
            if key in categories:continue
            if not b.tail(left):continue
            categories.add(key)
            safe=power.coverage(m)
            v=score_ready(m,True,safe,n,invite)
            rows.append(Choice('Offer' if invite else 'Direct',v,m,free=True,safe=safe,
                               cover=safe,quality=1.))
            if w>=6 or w==1:break
        if w>5:continue
        seen=set()
        for m,back,end,free in op.plants(b,h,w):
            key=(back.value,bool(free),m.value<GATES.get(w,0))
            if key in seen:continue
            seen.add(key)
            s=power.coverage(m)
            c=power.coverage(m,back)
            if free:
                v=.115+.88*c
                if w==3 and back.value>=KKJ:v=.994
                if w in (4,5) and n==11 and state.turn==0 and m.value<GATES[w]:
                    v=max(v,.70+.26*c)
            else:
                if c<.5:continue
                if wide is None:
                    wide=(op.Replies(b,state.pool,min(sum(state.pool)-1,24),[None],64)
                          if n<20 and state.q.count(None)>=14 else power)
                v=.38*c+.46*wide.coverage(back)+.16*power.coverage(back)
                if w in (4,5) and state.turn==0 and n==11 and m.value<GATES[w]:
                    v*=.69
                if w==3 and back.value>=KKJ:v=max(v,.84)
                if w==2 and back.value>1312:v=max(v,.88)
                if n>=20:v=.78*c+.22*power.coverage(back)
            rows.append(Choice('Dual' if free else 'Relay',v,m,back,bool(free),True,s,c,1.))
    if sum(h)>=5 and sum(max(0,1-h[i]) for i in (1,7,2,9))<=h[0]:
        t=next(t for t in b.tables[4].templates if t.value==1729 and t.kind=='prime')
        m=natural(t,h)
        left=subtract(h,m.need)
        if b.tail(left):
            rows.append(Choice('Flip',.955,m,free=True,safe=.955,cover=.955,quality=1.))
    if state.can_draw:
        rows.append(Choice('Draw',draw_weight(h,n)))
    # A natural cut retains initiative. The next draw is selected in the new state.
    if state.q and h[5] and h[7] and sum(h)>=7 and (state.drawn or state.turn>0):
        m=natural(b.cut57(),h)
        rows.append(Choice('Cut',.49 if n>=20 else .635,m,safe=1.,cover=1.))
    return shortlist(rows,14)


def outlook(b,h,n,power):
    if not sum(h):return 1.
    if b.tail(h):return 1.
    best=0.
    for w in range(min(11,sum(h)-1),0,-1):
        seq=next(b.sets(h,w,limit=80),None)
        if seq and not special_exposed(seq[0]):
            best=max(best,power.coverage(seq[0]))
            if best==1:break
    return .15+.80*best


def defend(state):
    b,h,w,x,n=state.book,state.h,state.w,state.x,state.n
    plays=list(b.options(h,w,x,remainder=True))
    for m,left in plays:
        if not sum(left):return [Choice('End',1.,m,free=True,safe=1.,cover=1.)]
    power=op.Replies(b,state.pool,n,state.q,80)
    early=state.turn==1
    held=bool(b.tail(h))
    rows=[]
    if state.can_draw:
        rows.append(Choice('Draw',.63 if not held else .37))
    if early and w in (2,3,4,5) and n>w and state.q and len(state.q)>2:
        s=.095
        if w==3 and x<50000:s=.16 if n==8 else .20
        if w==5 and x<10000000:s=.27 if n==7 else .19
        if w==4 and x<1000000:s=.12 if n==7 else .21
        rows.append(Choice('Refill',s if state.drawn else .04))
    if not plays:
        return rows
    if w==1:
        plays.sort(key=lambda z:not z[0].cut)
    ready=[]
    options=[]
    keep=[]
    seen=set()
    top=plays[0][0]
    for i,(m,left) in enumerate(plays):
        if i%128==0:check()
        free=bool(b.tail(left))
        if m.cut and free:return [Choice('End',1.,m,free=True,safe=1.,cover=1.)]
        if i and special_exposed(m):continue
        key=(free,high(left),faces(left),m.cut)
        if key in seen:continue
        seen.add(key)
        item=(m,left,free)
        (ready if free else options).append(item)
    if w<=5 and sum(h)>2*w:
        for m,back,end,free in op.plants(b,h,w,x):
            if len(keep)>=18:break
            if w==3 and top.value>=KKJ and back.value<KKJ:continue
            c=power.coverage(m,back)
            v=.16+.82*c if free else .13+.66*c
            if early and w==3:
                if back.value>=KKJ:v=.96 if free else .80
                elif top.value>=KQK:v*=.68
            keep.append(Choice('Pin',v,m,back,bool(free),True,power.coverage(m),c,1.))
    rows.extend(keep)
    for index,(m,left,free) in enumerate(ready[:7]+options[:7]):
        s=power.coverage(m)
        if m.size==3 and early and top.value>=KKJ and m.value<KKJ:s*=.35
        if w in (3,4,5) and early and top.value>=TRUMPS[w] and m.value<TRUMPS[w]:s*=.65
        if free:
            q=1.
        elif m==top or index<3 or (not ready and index<6):
            q=outlook(b,left,n,power)
        else:
            q=.22+.05*high(left)
        v=s*(.31+.69*q)+.015*high(left)+.03*(m==top)
        if m==top and not free and early and w in (2,3,4,5):
            v=max(v,.17+.58*s)
        if m.cut:v=max(v,.46+.50*q)
        if w==3 and m.value>=KKJ:v=.99 if free else max(v,.75)
        rows.append(Choice('Block' if free else 'Contest',clamp(v),m,free=free,
                           safe=s,cover=s,quality=q))
    return shortlist(rows,12)
