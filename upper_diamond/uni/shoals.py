"""Registered plans before committing to an opening all-out.

Use only the public position, before any invocation of the existing trial
generator. No rank or spelling of an off-list trial can enter this search.
"""

from upper_diamond.move_safety import special_exposed
from upper_diamond.opening_master import subtract
from upper_diamond.tako import _table as tab
from .position import Choice


def eligible(s):
    return (s.drawn and not s.reverse and not s.w and sum(s.h)==12
            and bool(s.q) and (s.turn,s.n)==(1,24))


def table(s):
    """Use the shared long-hand solver, with all three-card responses left alone."""
    b=s.book.base
    mode=2048+512+256+186
    answer=tab.choose_set(b,s.h,s.pool,s.n,s.q,s.reserve,0,None,mode,False)
    if answer[0]<10000:
        alt=tab.change(b,s.h,s.pool,s.n,s.q,s.reserve,0,None,mode,False)
        if alt and alt[0]>answer[0]:answer=alt
    v,line,kind,d=answer
    if not line or v<3650:return
    m=line[0]
    if special_exposed(m) and kind!='switch':return
    safe=(d.get('safe') or 0)/1000
    return Choice('Push',v/10000,m,free=bool(s.book.tail(subtract(s.h,m.need))),
                  safe=safe,cover=safe,quality=v/10000)


def choose(s):
    if not eligible(s):return None
    proposal=table(s)
    if proposal and round(proposal.safe,3)>=.4:
        return proposal
