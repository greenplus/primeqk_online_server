"""Uni decisions. One public snapshot, one clock, one committed action."""
from copy import copy
from random import SystemRandom
import cpu_player as cpu
from upper_diamond import kappa_recovery as recovery, tako
from upper_diamond.opening_master import bind_move,no_plan_action,subtract
from upper_diamond.public_control import legal
from upper_diamond.master_budget import check
from upper_diamond.move_safety import natural_sequence
from .position import public
from .tactics import attack,defend,draw_weight
from . import middle, attempt, evaluation


def mark(p,a,reason,detail,certainty='heuristic'):
    if detail and (detail.get('extension') or detail.get('counterfactual')=='four'):
        p.nautilus_earlier=True
    p.master_maguro_detail=detail
    p.master_maguro_reason=reason
    p.diamond_last_route_kind='U-'+reason
    p.diamond_last_certainty=certainty
    return a


def play(p,r,s,m,reason,detail):
    assert legal(m,r) and natural_sequence(s.h,(m,))
    cand=bind_move(m,p.hand)
    act=recovery.commit(p,r,'nautilus',reason,cpu.candidate_to_action(cand),candidate=cand)
    detail.update(width=m.size,number=str(m.value),cost=m.used_count)
    return mark(p,act,reason,detail)


def score(p,s,options):
    trace={}
    prior=[a.prior for a in options]
    neural=None
    scores=prior
    remembered=getattr(p,'nautilus_echo',None)
    if s.stage=='lead' and s.turn==3 and remembered:
        from .tenth import continuation
        scores=continuation(s,options,remembered)
    if s.stage in ('open','defend','chase') and options[0].kind!='End':
        scores,neural=evaluation.evaluate(s,options,trace)
    i=max(range(len(scores)),key=scores.__getitem__)
    a=options[i]
    detail=dict(stage=s.stage,choices=len(options),score=round(scores[i],4),**a.brief())
    if neural is not None:
        before=max(range(len(prior)),key=prior.__getitem__)
        detail.update(pred=round(neural[i],5),changed=i!=before,
                      original=options[before].kind,original_width=options[before].move.size if options[before].move else 0)
        notes={}
        if len(scores)>1:
            j=max((j for j in range(len(scores)) if j!=i),key=scores.__getitem__)
            runner=options[j]
            notes.update(second=runner.kind,width=runner.move.size if runner.move else 0,
                         value=round(float(scores[j]),4))
        if s.stage in ('open','chase','lead') and a.move and a.kind not in ('Flip','Cut'):
            notes.update(safe=round(a.safe,4),cover=round(a.cover,4))
        if 'mixed' in trace:notes['mixture']=round(float(trace['mixed'][i]),5)
        if 'exit' in trace:
            notes['exit']=round(trace['exit'],4)
            if a.move and not a.move.cut:
                notes['guard']=round(trace['guard'][a.move.value],4)
        if notes:detail['explain']=notes
    if s.stage=='lead' and s.turn==3 and remembered:
        detail['echo']=True
    return a,detail


def finish(p,r,s,m):
    return play(p,r,s,m,'End',dict(stage=s.stage,free=True))


def expansion(p,r,s):
    if s.turn==1 and not s.w and s.drawn and not s.reverse and sum(s.h)==12:
        from .shoals import choose
        if a:=choose(s):
            d=dict(stage=s.stage,extension='chase',mode='after/Clear63',
                   original='Expand',changed=True,**a.brief())
            return play(p,r,s,a.move,a.kind,d)
    return mark(p,no_plan_action(p,r),'Expand',dict(stage=s.stage),'unclassified')


def small(p,r,s):
    b,h,n,w=s.book,s.h,s.n,s.w
    if w:
        if w in (4,5) and s.turn==2 and s.drawn and getattr(p,'nautilus_follow',None):
            from .riposte import after
            return after(p,r,s)
        if w!=3 and s.drawn and getattr(p,'nautilus_lower',None):
            from .continuation import after
            return after(p,r,s)
        if w in (4,5) and s.turn==2 and getattr(p,'nautilus_extra',None):
            from .harvest import after_draw
            return after_draw(p,r,s)
        choices=defend(s)
        if choices and choices[0].kind=='End':return finish(p,r,s,choices[0].move)
        if s.turn>1:
            for seq in b.sets(h,w,s.x):
                if len(seq)==1:return finish(p,r,s,seq[0])
                if len(seq)>1:
                    if s.turn==2 and w in (4,5):
                        from .riposte import before
                        if revised:=before(p,r,s,seq[0],'Retake','close/ready'):return revised
                    return play(p,r,s,seq[0],'Retake',dict(stage=s.stage,free=True))
            if b.tail(h) and not s.drawn and getattr(p,'nautilus_wait',None)!=h:
                if s.can_draw:
                    from .third import redraw
                    if redraw(s):
                        return mark(p,cpu.CpuAction('draw'),'Rescue',dict(stage=s.stage))
                p.nautilus_wait=h
                if w in (4,5) and s.turn==2 and r.first_player_id==p.id:
                    from .harvest import decide as hold
                    if chosen:=hold(p,r,s):
                        p.master_maguro_detail.update(extension='hold',mode='both-only',original='Keep',changed=True)
                        p.nautilus_earlier=True
                        return chosen
                if w!=3 and s.can_draw and not s.reverse:
                    from .continuation import before
                    if adjustment:=before(p,r,s,'catch'):return adjustment
                return mark(p,cpu.CpuAction('pass'),'Keep',dict(stage=s.stage))
    else:
        choices=attack(s)
        if s.turn>0 and n<20 and not any(a.move for a in choices):
            return None
    if choices:
        a,d=score(p,s,choices)
        # Unchanged Coral18 response on every three-card field, both before
        # drawing and after. All Uni-specific interventions exclude width 3.
        if w==3 and s.turn==1:
            from .tenth import fits,adjust
            if fits(s):
                from .thirteenth import decide
                a,d=adjust(s,choices,a,d)
                a,d=decide(p,s,choices,a,d)
                if a.move:p.nautilus_echo=a.move.value
        if not w and s.turn==0 and a.kind=='Offer':
            from .inlet import choose as choose_lead
            a,d=choose_lead(s,choices,a,d,'scope')
        if a.kind=='Draw':
            return mark(p,cpu.CpuAction('draw'),'Draw',d)
        if a.kind=='Refill' and w in (4,5) and s.turn==1:
            if w==4:
                from .four import eligible
                from .marina import propose
                mode='filter:pier/Sound44'
                allowed=eligible(p,r,s,choices)
            else:
                from .five import propose
                mode='atoll/Sand50'
                allowed=(not s.reverse and s.last in (11,12) and s.last-n>=w
                         and sum(h)==11+int(s.drawn) and len(r.deck)>len(p.hand)
                         and r.first_player_id==r.last_play_player_id!=p.id
                         and any(c.move for c in choices))
            if allowed:
                registered=[c for c in choices if c.move]
                primary,info=score(p,s,registered)
                reply,extra=propose(s,registered,primary,a,d,mode)
                if reply:
                    # Same invalid-only generator as all_out. The intent is fixed
                    # before this feasibility check. No samples enter the model.
                    # Live SystemRandom is stateless. Only a reproducible PRNG
                    # can be forked and advanced conditionally.
                    probe=p.rng if isinstance(p.rng,SystemRandom) else copy(p.rng)
                    payload=cpu.build_composite_practice_all_out_payload(
                        p,r,rng=probe,require_invalid=True,recovery=False)
                    if payload is None:
                        # This was never a refill opportunity. Match the original
                        # no-payload path including its RNG advance, without retrying.
                        if probe is not p.rng:
                            p.rng.setstate(probe.getstate())
                        recovery.note(p,r,'orca','no-payload')
                        return play(p,r,s,registered[0].move,'Contest',dict(stage=s.stage,no_refill=True))
                    a=reply
                    d=dict(stage=s.stage,choices=len(choices),primary_score=info['score'],
                           **a.brief(),**extra)
                else:
                    d.update(extra)
        if a.kind=='Refill':
            act=recovery.all_out(p,r,'orca',inside_selector=False)
            if act:return mark(p,act,'Refill',d)
            fallback=next((x for x in choices if x.move),None)
            if fallback:
                return play(p,r,s,fallback.move,'Contest',dict(stage=s.stage,no_refill=True))
        elif a.move:
            if not w and s.drawn and s.stage in ('open','chase') and d['score']<draw_weight(h,n)-.065:
                return expansion(p,r,s)
            if not w and s.turn==0 and a.kind=='Dual' and not d.get('extension'):
                from .quarry import choose as select_dual
                a,d=select_dual(s,a,d,'wide')
            if a.backup:
                p.nautilus_back=(subtract(h,a.move.need),a.backup)
            return play(p,r,s,a.move,a.kind,d)
    if not w:
        if s.drawn and (s.turn==0 or n>=20):
            return expansion(p,r,s)
        return
    if s.can_draw:
        return mark(p,cpu.CpuAction('draw'),'Find',dict(stage=s.stage))
    # The unregistered attempt stays behind the unchanged Orca/Manta interface.
    if 5<=w<=11 and s.turn<=3:
        return attempt.last_chance(p,r,b,h)
    return mark(p,cpu.CpuAction('pass'),'Pass',dict(stage=s.stage))


def select(p,r,fb):
    check()
    s=public(p,r)
    b,h,n,w=s.book,s.h,s.n,s.w
    prior=getattr(p,'nautilus_back',None)
    p.nautilus_back=None
    if not w:
        if end:=b.tail(h):return finish(p,r,s,end[0])
        if s.turn==2 and s.drawn and getattr(p,'nautilus_tide',None):
            from .tide import received
            return received(p,r,s)
    if w>25:return mark(p,cpu.CpuAction('pass'),'Wide',dict(stage=s.stage))
    if prior and not s.reverse:
        left,m=prior
        if left==h and legal(m,r) and natural_sequence(h,(m,)) and b.tail(subtract(h,m.need)):
            if w:
                # Always consider every registered immediate finish before
                # deciding to draw against a low return.
                for cand in b.options(h,w,s.x):
                    if cand.need==h:return finish(p,r,s,cand)
                if s.turn==2 and w in (4,5):
                    from .riposte import before
                    if revised:=before(p,r,s,m,'Reserve','close/ready'):return revised
            elif s.turn==2 and n>=20:
                from .tide import assess
                if action:=assess(p,r,s,m,'forecast'):return action
            return play(p,r,s,m,'Reserve',dict(stage=s.stage,free=True))
    if not w and not r.reserve:
        if tako.remember(p,r)>=3:p.master_narwhal_commit=12
        if getattr(p,'master_narwhal_commit',0):
            p.master_narwhal_commit-=1
            return tako.leave(p,r,fb)
    else:p.master_narwhal_commit=0
    if (not s.reverse and sum(h)<=13 and
        (n<=13 or (not w and s.turn==1 and r.opening_all_out_failed and n>=20))):
        if act:=small(p,r,s):return act
    from .twelfth import choose
    reason,m,d=middle.choose(s)
    d['stage']='middle'
    reason,m,d=choose(p,s,reason,m,d)
    if s.n==sum(s.pool):
        from .fifteenth import choose as late
        reason,m,d=late(s,reason,m,d,'broad')
    if reason=='Recover':
        act=recovery.all_out(p,r,'n',inside_selector=False)
        if act:
            if 'branch' in d:
                for key in ('cost','width','number'):d.pop(key,None)
            return mark(p,act,'Recover',d,'unclassified')
        if 'branch' in d:
            reason=d.pop('branch')['original']
        else:
            reason='Reserve' if m else 'Pass'
    if m and reason not in ('Draw','Pass'):
        return play(p,r,s,m,'Sea-'+reason,d)
    if 'branch' in d:
        for key in ('cost','width','number'):d.pop(key,None)
    return mark(p,cpu.CpuAction('draw' if reason=='Draw' else 'pass'),reason,d)
