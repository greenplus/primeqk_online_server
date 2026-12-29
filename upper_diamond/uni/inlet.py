"""Choose a safer opening when Coral18 relies on a low four or five drawing a penalty."""
from upper_diamond.master_budget import check

from upper_diamond.move_safety import special_exposed
from .position import high,faces,Choice
from .tactics import GATES,draw_weight


def score(c):
    if c.kind=='Direct':
        return c.safe*(.91 if c.move.size>=8 else .99)
    if c.kind=='Dual':
        return c.cover
    if c.kind=='Relay':
        return .82*c.cover+.18*c.prior
    return c.prior


def folded(s,choices,initial):
    """Look for a second four or five with a finish and keep a free exit as well."""
    b=s.book
    selected=None
    value=-1.
    for w in (4,5):
        table=b.tables[w]
        for i,(m,left) in enumerate(b.options(s.h,w,remainder=True)):
            if i%16==0:check()
            if m.used_count!=w or m.value>=GATES[w] or special_exposed(m) or not b.tail(left):continue
            if sum(left)<=w:continue
            seq=next(b.sets(left,w,m.value),None)
            if not seq or len(seq)<2:continue
            guard=seq[0]
            from bisect import bisect_right
            q=bisect_right(table.values,guard.value)/len(table.values)
            low=bisect_right(table.values,m.value)/len(table.values)
            v=q+.08*low+.06*high(left)+.02*faces(left)
            if v>value:
                value=v
                selected=Choice('Dual',initial.prior,m,guard,True,True,quality=1.)
    return selected


def eligible(s,initial,d):
    return (not s.w and s.turn==0 and not s.reverse and s.n==11 and initial.kind=='Offer'
            and initial.move and initial.move.size in (4,5)
            and (not s.drawn or d['score']>=draw_weight(s.h,s.n)-.065))


def choose(s,options,initial,d,mode):
    """Start at an actual offer. Do not modify the response to an opponent's lead."""
    if not eligible(s,initial,d):return initial,d
    alts=[c for c in options if c.move and c.move.size!=3 and c.kind in ('Direct','Dual','Relay')]
    wide=[c for c in alts if c.kind=='Direct' and c.move.size>=6]
    dual=[c for c in alts if c.kind=='Dual']
    best=lambda opts:max(opts,key=score,default=None)
    nextdraw=next((c for c in options if c.kind in ('Cut','Draw')),None)
    choice=None
    if mode=='wide':choice=best(wide)
    elif mode=='attack':choice=best(alts)
    elif mode=='draw':choice=nextdraw
    elif mode=='reserve':choice=folded(s,options,initial)
    elif mode=='guard':
        choice=best(alts)
        if not choice or score(choice)<.58:
            choice=folded(s,options,initial) or nextdraw
    elif mode=='dual':
        choice=best(dual) or folded(s,options,initial)
    elif mode in ('scope','helm','fend'):
        from .fort import choose as rerank
        choice=rerank(s,options,initial,mode)
        if choice and (choice.move,choice.backup)==(initial.move,initial.backup):
            return initial,d
    else:raise ValueError(mode)
    if choice is None:return initial,d
    # Reach this branch only after the original score cleared the expand threshold.
    # Keep the same decision to commit to a registered opening, never call a guess here.
    detail=dict(stage=s.stage,extension='lead',mode=mode,original=initial.kind,
                original_width=initial.move.size,original_number=str(initial.move.value),
                changed=True,score=d['score'],alternative=round(score(choice),5),**choice.brief())
    return choice,detail
