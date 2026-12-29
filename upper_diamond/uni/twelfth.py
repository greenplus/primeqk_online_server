"""Compare the exposed reply to a pass and a field-bound replenishment.

The common solver is evaluated in synthetic allocations of only the public
multiset. No draw from the actual deck is available. Playing and declining
cannot use different hidden samples.
"""
from time import perf_counter

from functools import lru_cache
from upper_diamond.master_budget import CURRENT,check
from upper_diamond.opening_master import counts,subtract
from upper_diamond.tako import _table as tab

import json
from pathlib import Path

TARGETS=('challenge','shift','relay','pressure','triple','reserve')
ARMS=('Pass','Buy')


def eligible(s,reason,m):
    return (s.turn>=2 and 1<=s.w<=12 and sum(s.h)>=17 and s.n>=12 and bool(s.q)
            and reason in TARGETS and m is not None and not m.cut and m.used_count<sum(s.h))


def key(h,rev):
    return h[0]+h[1 if rev else 13]


def options(s,m,limit=8):
    """Compare exposed counterplay and the free lead after two different concessions."""
    z=tab.solver(s.book.base,s.reverse)
    hand=tab.pack(s.h)
    left=tab.pack(subtract(s.h,m.need))
    cap=perf_counter()+.83
    if CURRENT.get():cap=min(cap,CURRENT.get().search_deadline-.57)
    @lru_cache(None)
    def strength(a,b,w=0,above=0):
        check()
        if perf_counter()>=cap:raise tab.Exhausted
        plan=tab.Plan.from_buffer_copy(z.probe_bytes(a,b,w,above))
        return tab.grade(plan)
    def withdraw(ours,opp,queue):
        lead=strength(opp,ours)
        after=strength(ours,opp)
        if queue:
            full=opp+(1<<(4*queue[0]))
            lead=max(lead,.98*strength(full,ours))
            after=min(after,strength(ours,full))
        return lead,after
    rows=[]
    material=tuple(m.physical[m.size:])
    for other,stock in tab.worlds_of(s.pool,s.n,s.q,limit):
        try:
            # Passing returns the locked displays to the tail. An invalid
            # formula takes its penalty before the field is returned.
            grab=stock[:sum(s.h)]
            bought=hand+tab.pack(counts(grab))
            p_worry,p_after=withdraw(hand,other,stock+s.reserve)
            b_worry,b_after=withdraw(bought,other,stock[len(grab):]+s.reserve)
            q=stock+material
            threat=strength(other,left,m.size,z.power(m.value))
            counter=0.
            if q:
                larger=other+(1<<(4*q[0]))
                threat=max(threat,.98*strength(larger,left,m.size,z.power(m.value)))
                counter=z.maxplay(larger,m.size)>z.power(m.value)
            our_lead=strength(left,other)
            rows.append((p_worry,p_after,b_worry,b_after,threat,our_lead,counter,
                         key(counts(grab),s.reverse),threat>=.86,b_worry>=.86,p_worry>=.86))
        except tab.Exhausted:break
    if len(rows)<max(3,limit//2):return None
    return [sum(col)/len(col) for col in zip(*rows)]

NAMES=('width','other','cards','stock','face_down','known','rev','drawn','paid','keys_spent',
       'us','them','excess','before','height','score','expected','pass_value','safe','opp_short',
       'pass_threat','pass_strength','buy_threat','buy_strength','reply_threat','reply_strength',
       'higher','key_gain','reply_close','buy_close','pass_close',
       'buy_over_reply','pass_over_reply','buy_advantage','pass_advantage','reply_advantage',
       'buy_over_pass','threat_delta','recovery_delta','keys_after','weak_4','strong_4',
       'odd_width','long_lead','normal_cover','charge')+TARGETS


def vector(s,reason,m,d):
    sim=options(s,m)
    if sim is None:return
    q=s.q;pool=s.pool
    k=key(s.h,s.reverse)
    pk=key(pool,s.reverse)*s.n/sum(pool)
    pp,pa,bp,ba,rp,ra,higher,gain=sim[:8]
    after=k-key(m.need,s.reverse)
    val=d.get('score',0)/10000
    known_keys=sum(v in (0,1 if s.reverse else 13) for v in q[:sum(s.h)])
    base=[s.w,s.n,sum(s.h),len(q),q.count(None),known_keys,s.reverse,s.drawn,m.used_count,
          key(m.need,s.reverse),k,pk,k-pk,len(str(s.x))-s.w,len(str(m.value))-s.w,val,
          d.get('expected') or 0.,d.get('pass_value') or 0.,(d.get('safe') or 0)/1000,s.n<=s.w+6]
    derived=[rp-bp,rp-pp,ba-bp,pa-pp,ra-rp,ba-pa,pp-bp,bp-pa,after,s.w==4 and s.x<10**7,
             s.w==4 and s.x>=10**7,s.w%2,s.w>=7,not s.reverse and not s.drawn and s.w<=5,
             val<.56 and gain>.5]
    a=base+sim+derived+[reason==v for v in TARGETS]
    assert len(a)==len(NAMES)
    return [round(float(x),6) for x in a]


@lru_cache(1)
def model():
    spec=json.loads((Path(__file__).parent/'weights'/'branch.json').read_bytes())
    assert tuple(spec['fields'])==NAMES and tuple(spec['actions'])==('Reply',*ARMS)
    assert spec['model'] in ('tree','linear')
    return spec


def predict(spec,fields):
    if spec['model']=='linear':
        z=[(v-c)/s for v,c,s in zip(fields,spec['mean'],spec['scale'],strict=True)]+[1.]
        effects=[sum(x*w[j] for x,w in zip(z,spec['coeff'],strict=True)) for j in range(2)]
    else:
        node=spec['tree']
        while 'index' in node:
            node=node['below' if fields[node['index']]<=node['cut'] else 'above']
        effects=node['effect'][1:]
    return [spec['margin'],*effects]


def choose(p,s,reason,m,d):
    """One intervention per game, on the first eligible decision just as in training."""
    if getattr(p,'counter_used',False) or not eligible(s,reason,m):return reason,m,d
    p.counter_used=True
    fields=vector(s,reason,m,d)
    if fields is None:return reason,m,d
    scores=predict(model(),fields)
    chosen=max(range(3),key=scores.__getitem__)
    if not chosen:return reason,m,d
    d.update(branch=dict(original=reason,effect=round(scores[chosen],5),
                         other=round(scores[3-chosen],5),margin=scores[0]))
    return ('Pass' if chosen==1 else 'Recover'),m,d
