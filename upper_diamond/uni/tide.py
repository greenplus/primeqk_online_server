"""Revalue a promised move after an unexpected opening penalty.

Only a free lead with a visible 20+ card rival is handled here. A full
registered exit, if any, remains the caller's first choice. Using a draw
releases the old reservation. The card is received from the game engine.
"""
import cpu_player as cpu
from upper_diamond.kuroshio.initiative import Replies
from upper_diamond.kuroshio.current import augment
from .moves import natural
from upper_diamond.opening_master import subtract
from upper_diamond.master_budget import check
from upper_diamond.move_safety import special_exposed
from .position import high,faces


def eligible(p,s,m):
    return (s.turn==2 and not s.reverse and not s.w and s.can_draw and s.n>=20 and
            m.size in (2,4,5) and not getattr(p,'nautilus_earlier',False))


def plan(s,h,power):
    """Best first play with registered exit. Accept only legal, natural costs."""
    winner=None
    for w in range(min(sum(h)-1,11),0,-1):
        check()
        for seq in s.book.sets(h,w):
            m=seq[0]
            if special_exposed(m) or m.cut:continue
            value=power.coverage(m)
            if not winner or value>winner[0]:winner=value,m
            break
    return winner


def chance(s,h,power):
    if s.book.tail(h):return 1.
    top=plan(s,h,power)
    if top and top[0]>=.90:return top[0]
    v=top[0] if top else 0.
    # If a registered play needs another turn to finish, put only a
    # discounted value on it, based on the remaining cards.
    for w in range(1,min(11,sum(h)-1)+1):
        m=s.book.strongest(h,w)
        if not m or special_exposed(m):continue
        p=power.coverage(m)
        if p<=v:continue
        rest=subtract(h,m.need)
        if not sum(rest):return 1.
        value=.11+.105*min(3,high(rest))+.025*min(4,faces(rest))
        if m.cut or h[5] and h[7] and w==2:value=max(value,.42)
        v=max(v,p*value)
    if h[5] and h[7]:v=max(v,.36)
    return v


def assess(p,r,s,m,mode):
    from .policy import play,mark
    if not eligible(p,s,m):return
    table=Replies(s.book,s.pool,s.n,s.q,128)
    initial=table.coverage(m)
    if initial>.93:return
    best=plan(s,s.h,table)
    current=max(initial,best[0] if best else 0.)
    d=dict(extension='reset',stage=s.stage,mode=mode,original='Reserve',changed=True,
           previous=str(m.value),initial=round(initial,5),firm=round(current,5))
    need=False
    if mode=='pool':
        need=current<.7
    elif mode=='forecast':
        if current<.85:
            population=(s.pool if s.q[0] is None else tuple(int(i==s.q[0]) for i in range(14)))
            v=0.
            for k,n in enumerate(population):
                if n:
                    check()
                    v+=n*chance(s,augment(s.h,k),table)
            v/=sum(population)
            d['expected']=round(v,5)
            need=v>current+.04
    elif mode!='scoop':raise KeyError(mode)
    if need:
        p.nautilus_tide=s.turn,s.n,m.size
        return mark(p,cpu.CpuAction('draw'),'Draw',d)
    if best and best[0]>initial+.02:
        return play(p,r,s,best[1],'Retake',d)


def received(p,r,s):
    from .policy import play
    from . import middle
    turn,n,width=p.nautilus_tide
    p.nautilus_tide=None
    assert s.drawn and not s.w and not s.reverse and (turn,n)==(s.turn,s.n) and n>=20
    power=Replies(s.book,s.pool,n,s.q,128)
    top=plan(s,s.h,power)
    d=dict(stage=s.stage,tide='drawn')
    if top and top[0]>=.30:
        return play(p,r,s,top[1],'Retake',dict(d,estimate=round(top[0],5)))
    if s.h[5] and s.h[7]:
        return play(p,r,s,natural(s.book.cut57(),s.h),'Cut',d)
    if top and top[0]>.14:
        return play(p,r,s,top[1],'Retake',dict(d,estimate=round(top[0],5)))
    reason,m,notes=middle.choose(s)
    if m and reason not in ('Recover','Pass','Draw'):
        return play(p,r,s,m,'Sea-'+reason,dict(notes,stage='middle',tide='shared'))
    m=top[1] if top else s.book.strongest(s.h,width)
    assert m
    return play(p,r,s,m,'Direct',d)
