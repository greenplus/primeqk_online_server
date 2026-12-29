"""At the first recapture, protect an exit or increase the hand before yielding.

A draw, if requested, is resolved by the server between calls. A purchase must
be an intentionally invalid composite on the current field. No guess is used.
"""
import cpu_player as cpu
from upper_diamond import kappa_recovery as recovery


def eligible(s):
    # This hook is called after checking for a registered return with an exit
    # and only when the ordinary policy would pass without drawing.
    return (s.turn==2 and s.w in (4,5) and not s.reverse and not s.drawn and
            s.can_draw and sum(s.h)<=11 and s.n<=11)


def submit(p,r,s,key,d):
    from .policy import mark,play
    if key in ('Buy','DrawBuy'):
        attempt=recovery.all_out(p,r,'orca',inside_selector=False)
        if attempt is not None:
            assert attempt.kind=='play_composite'
            return mark(p,attempt,'Refill',d)
        d['no_refill']=True
    if s.drawn:
        # Choose a legal ready reply first. On a failed extra draw preserve
        # the exit unless there is no longer one to preserve.
        line=next(s.book.sets(s.h,s.w,s.x),None)
        if line:
            return play(p,r,s,line[0],'Retake',d)
        m=s.book.strongest(s.h,s.w,s.x)
        if m and not s.book.tail(s.h):
            return play(p,r,s,m,'Contest',d)
    return mark(p,cpu.CpuAction('pass'),'Keep',d)


def after_draw(p,r,s):
    saved=getattr(p,'nautilus_extra',None)
    if not saved:return
    p.nautilus_extra=None
    turn,w,x,key=saved
    assert s.drawn and (s.turn,s.w,s.x)==(turn,w,x) and key in ('Draw','DrawBuy')
    return submit(p,r,s,key,dict(stage=s.stage,continuation31=key))


def decide(p,r,s):
    from .policy import mark
    if not eligible(s):return
    p.nautilus_extra=(s.turn,s.w,s.x,'DrawBuy')
    return mark(p,cpu.CpuAction('draw'),'Draw',dict(stage=s.stage,harvest=dict(target='DrawBuy')))
