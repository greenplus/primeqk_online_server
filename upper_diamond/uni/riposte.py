"""A small overcall on our first lead may be preparing a bigger return.

The starting play was ours, followed by a real overcall. This is disjoint
from deciding what to do when the opponent opens with four, and does not
use a penalty or an off-list trial. No rival identity or hidden ranks enter.
"""
import cpu_player as cpu
from upper_diamond.master_budget import check
from upper_diamond.move_safety import special_exposed
from upper_diamond.opening_master import subtract


def low(w,number):
    return w in (4,5) and number<10**(w+2)


def usable(p,r,s):
    return (s.turn==2 and not s.reverse and low(s.w,s.x)
            and s.n+1>=s.w and s.n<=12-s.w and s.can_draw
            and r.first_player_id==p.id and not getattr(p,'nautilus_earlier',False))


def maximum(s):
    top=s.book.strongest(s.h,s.w,s.x)
    if top and special_exposed(top):
        for m in s.book.options(s.h,s.w,s.x):
            if not special_exposed(m):return m
    return top


def before(p,r,s,m,original,mode):
    from .policy import mark,play
    if not usable(p,r,s):return
    assert m.size==s.w and m.value>s.x
    assert original in ('Reserve','Retake')
    how=mode
    if '/' in mode:
        rule,how=mode.split('/')
        if rule=='small':
            if s.w!=4 or s.n>7 or m.value>=10**7:return
        elif rule=='close':
            if s.w!=4 or s.x>=10**5 or m.value>=10**7:return
        elif rule=='plain':
            if s.w!=4 or s.n>7 and (s.x>=10**5 or m.value>=10**7):return
        elif rule=='thin':
            if s.n>11-s.w:return
        else:raise KeyError(mode)
    top=maximum(s)
    assert top
    record=dict(stage=s.stage,original=original,extension='riposte',mode=mode,changed=True,
                old_value=str(m.value),old_width=m.size,peak=str(top.value),
                immediate=bool(s.book.tail(s.h)),public_n=s.n,response=str(s.x))
    if how=='skip':
        if not s.book.tail(s.h):return
        p.nautilus_wait=s.h
        return mark(p,cpu.CpuAction('pass'),'Keep',record)
    if how=='raise':
        if top.value<=m.value:return
        return play(p,r,s,top,'Contest',record)
    assert how in ('draw','ready')
    p.nautilus_follow=(s.turn,s.w,s.x,how)
    return mark(p,cpu.CpuAction('draw'),'Draw',record)


def after(p,r,s):
    from .policy import play
    i,w,x,how=p.nautilus_follow
    p.nautilus_follow=None
    assert s.drawn and w in (4,5) and (i,w,x)==(s.turn,s.w,s.x)
    check()
    m=maximum(s)
    assert m
    for cand in s.book.options(s.h,w,x):
        if cand.need==s.h:return play(p,r,s,cand,'End',dict(stage=s.stage,riposte=how))
    if how=='ready':
        for seq in s.book.sets(s.h,w,x):
            if not special_exposed(seq[0]):
                m=seq[0]
                break
    free=bool(s.book.tail(subtract(s.h,m.need)))
    return play(p,r,s,m,'Retake' if free else 'Contest',dict(stage=s.stage,free=free,riposte=how))
