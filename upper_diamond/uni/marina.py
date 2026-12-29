"""Respond to an opening four while keeping room to beat one more return.

The base plan is either Pier39 or a model that already chose its pin action.
A non-ready guard is never stored as a guaranteed continuation. Only the
ordinary Coral18 response policy may use that future hand.
"""
from upper_diamond.master_budget import check
from upper_diamond.move_safety import special_exposed
from .position import Choice
from . import four


def revise(s,initial,rule):
    assert (s.turn,s.w)==(1,4) and initial.backup and not s.reverse
    best=None
    strength=None
    for i,(m,left) in enumerate(s.book.options(s.h,4,s.x,remainder=True)):
        if i%16==0:check()
        if special_exposed(m) or sum(left)<4:continue
        over=s.book.strongest(left,4,m.value)
        if not over:continue
        ready=bool(s.book.tail(left))
        line=next(s.book.sets(left,4,m.value),None) if sum(left)>4 else None
        back=line[0] if line and len(line)>1 else None
        immediate=back.value if back else 0
        if rule=='steady':
            v=(immediate,ready,over.value,m.value)
        elif rule=='scale':
            v=(max(immediate,over.value),bool(back),ready,m.value)
        elif rule=='high':
            v=(max(immediate,over.value),bool(back),immediate,ready,m.value)
        else:raise ValueError(rule)
        if strength is None or v>strength:
            best=(Choice('Pin' if back else 'Block' if ready else 'Contest',0.,m,back,ready,bool(back),
                        quality=float(ready or bool(back))),over.value)
            strength=v
    if best:return best
    return initial,initial.backup.value


def propose(s,rows,primary,best,d,mode):
    rule,name=mode.split(':',1)
    choice,info=four.propose(s,rows,primary,best,d,name)
    info.update(mode=mode,initial_method=name)
    if rule=='filter' and choice:
        # Use the learned model only for keeping a refill. On acceptance,
        # use precisely the same registered plan as High60.
        choice,trace=four.propose(s,rows,primary,best,d,'pier')
        info.update(considered=info['response'],response=trace['response'],registered_rule='High60')
        rule='high'
    if choice and choice.backup and info.get('response') in ('pin','strongest_backup','both_exits'):
        adjusted,value=revise(s,choice,rule)
        info.update(preliminary=str(choice.move.value),initial_backup=str(choice.backup.value),
                    possible_guard=str(value),revised=bool(four.key(adjusted)!=four.key(choice)))
        return adjusted,info
    return choice,info
