"""Consider a draw on the first eligible later pass."""
import cpu_player as cpu
from . import harvest


def eligible(p,r,s,mode):
    if (not mode or s.turn<2 or not s.w or s.w==3 or s.reverse or not s.can_draw
        or s.n>13 or sum(s.h)>=13 or getattr(p,'nautilus_earlier',False)):return False
    if s.turn==2 and s.w in (4,5) and r.first_player_id==p.id:return False
    if mode=='reach' and sum(s.h)+1<s.w:return False
    return True


def before(p,r,s,mode):
    from .policy import mark
    if not eligible(p,r,s,mode):return
    p.nautilus_lower=(s.turn,s.w,s.x,mode)
    return mark(p,cpu.CpuAction('draw'),'Find',dict(stage=s.stage,extension='later',
              mode=mode,original='Keep',changed=True))


def after(p,r,s):
    from .policy import play
    stamp=p.nautilus_lower
    p.nautilus_lower=None
    i,w,x,mode=stamp
    assert s.drawn and (s.turn,s.w,s.x)==(i,w,x) and w and w!=3
    d=dict(stage=s.stage,continuation55=mode)
    b=s.book
    for m in b.options(s.h,w,x):
        if m.need==s.h:return play(p,r,s,m,'End',d)
    line=next(b.sets(s.h,w,x),None)
    if line:return play(p,r,s,line[0],'Retake',d)
    m=b.strongest(s.h,w,x)
    if m:return play(p,r,s,m,'Contest',d)
    return harvest.submit(p,r,s,'DrawBuy' if mode=='supply' else 'Draw',d)
