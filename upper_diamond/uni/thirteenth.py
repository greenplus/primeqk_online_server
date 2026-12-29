"""Evaluate the choice to draw before responding to a three-card lead.
"""
from pathlib import Path
from functools import lru_cache
import json
from upper_diamond.opening_master import subtract,counts
from upper_diamond.tamago_moves import kkj_gap
from . import sentry,tactics,features,tenth
from .position import high,faces

FIELD=('other','last','level','k_lead','high_lead','j_lead','x_lead','free','guard_only',
       'defense','nfaces','nk','nx','nj','nq','ktotal','jt','remain_k','gap','kcut','njoint','tail',
       'peak','has_block','has_pin','best_score','baseline_draw','baseline_buy')
PER_MOVE=('value','spend','free','pin','pin_value','pay_high','left_k','left_x','left_high',
          'left_j','left_gap','left_face','left_odd','maxrisk','risk','future','cover','prior',
          'peace_val','return_val','lead','draw_help','high_ready','best_trump')
NAMES=FIELD+tuple(k+f for k in ('main_','alt_') for f in PER_MOVE)+(
        'free_diff','pin_diff','threat_diff','power_diff','cost_diff','alt_diff','free_margin',
        'poor','only_gain','income','equal_risk','buy_value','margin')


def facts(s,rows,best,d,ordinary):
    """Compare two materially different registered replies, keeping the planned reserve."""
    if not ordinary:return None,None
    b=s.book
    h=s.h
    opts=[a for a in rows if a.move]
    if ordinary not in opts:opts.append(ordinary)
    free,only,risk=sentry.measure(s,opts)
    lead_counts=counts(s.reserve)
    peak=max(features.level(a.move.value,3) for a in opts)
    common=[s.n,s.last,features.level(s.x,3),lead_counts[13],faces(lead_counts),lead_counts[11],
            lead_counts[0],free,only,risk[s.x],faces(h),h[13],h[0],h[11],h[12],
            high(h),h[11]+h[0],high(s.pool),kkj_gap(h),min(h[5],h[7]),max(h),bool(b.tail(h)),
            peak,any(a.free for a in opts),any(a.backup for a in opts),
            d.get('score',0.),best.kind=='Draw',best.kind=='Refill']
    late=tenth.Next(s)
    def parts(a):
        m=a.move
        rem=subtract(h,m.need)
        stay=1. if a.free else late.opening(rem,m.value)
        stop=risk[m.value]
        v=0.
        if a.backup:
            v=features.level(a.backup.value,3)
            safe=late.prior.coverage(a.backup,m.value)
            stay=max(stay,safe)
            stop=min(stop,risk[a.backup.value])
        peace=(1.-risk[m.value])*stay
        recover=(risk[m.value]-stop)*.87
        mean=peace+recover
        ready=a.free and m.value>=tactics.KQK
        line=[features.level(m.value,3),m.used_count,a.free,bool(a.backup),v,high(m.need),
              rem[13],rem[0],high(rem),rem[11],kkj_gap(rem),faces(rem),
              sum(rem[i] for i in (1,3,7,9)),risk[m.value],stop,stay,a.cover,a.prior,
              peace,recover,mean,not a.free and stay<.75,ready,v>=9]
        return line
    main=parts(ordinary)
    def quality(t):
        a,z=t
        value=.79*z[20]+.08*z[17]+.13*z[16]+.022*z[22]+.015*z[23]
        if not a.free and not a.backup:value+=.08*(1-z[14])
        if z[3]!=main[3]:value+=.08
        if z[2]!=main[2]:value+=.05
        if z[0]!=main[0]:value+=.03
        return value
    alternatives=[(a,parts(a)) for a in opts if a.move.need!=ordinary.move.need]
    alternative,alt=max(alternatives,key=quality) if alternatives else (ordinary,main)
    buy=(1.-free)*(.47+.07*min(high(h),3))+.15*only
    extra=[main[2]-alt[2],main[3]-alt[3],main[14]-alt[14],main[0]-alt[0],
           main[1]-alt[1],alt[20]-main[20],free-main[14],main[20]<.25,
           only-main[20],main[20]-free,main[14]==alt[14],buy,main[20]-buy]
    vals=common+main+alt+extra
    assert len(vals)==len(NAMES)
    return [round(float(v),6) for v in vals],alternative


def decide(p,s,options,best,d):
    """Three-card response. Reassess a possible draw only before drawing."""
    if s.drawn or not s.can_draw:return best,d
    registered=[a for a in options if a.move]
    special=next((a for a in options if a.kind=='Draw'),None)
    if not special:return best,d
    if best.move:
        regular=best
    elif registered:
        from .policy import score
        regular,_=score(p,s,registered)
    else:regular=None
    changed=regular if best==special else special
    x,alternative=facts(s,options,best,d,regular)
    if x is None:return best,d
    mode='pre'
    idx,z=action(mode,x)
    selected=(best,changed,alternative)[idx]
    if not selected or selected==best:return best,d
    info=dict(stage=s.stage,score=round(selected.prior,4),choices=len(options),**selected.brief())
    info.update(changed=True,original=best.kind,original_width=s.w if best.move else 0,
                defense=dict(mode=mode,effect=round(z[idx],5),baseline=best.kind,arm=idx))
    return selected,info


@lru_cache(1)
def model():
    spec=json.loads((Path(__file__).parent/'weights'/'defense.json').read_bytes())
    assert tuple(spec['fields'])==NAMES
    return spec


def action(mode,x):
    from .twelfth import predict
    scores=predict(model()[mode],x)
    if mode=='pre':scores=scores[:2]
    return max(range(len(scores)),key=scores.__getitem__),scores
