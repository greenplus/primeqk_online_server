"""Only the first four-card response after Coral18 actually wants a refill.

The engine checks that the old invalid-only generator could really return an
action. This module never handles that generator, a seed, or an opponent ID.
"""
from bisect import bisect_right
from upper_diamond.master_budget import check
from upper_diamond.opening_master import counts,subtract
from upper_diamond.tamago_moves import kkj_gap
from .position import high,faces,Choice
from . import sentry,tactics

ARMS=('main','high','ready','pin','save')


def eligible(p,r,s,choices):
    # completed_turns also counts a preceding 57 or a preceding pass.
    return (s.turn==1 and s.w==4 and not s.reverse and s.last in (11,12)
            and s.last-s.n>=4 and sum(s.h)==11+int(s.drawn)
            and r.first_player_id==r.last_play_player_id!=p.id
            and len(r.deck)>len(p.hand) and any(c.move for c in choices))


def key(c):
    return (c.move.need,c.move.value,c.backup.value if c.backup else None,
            c.backup.need if c.backup else None)


def options(s,rows,primary):
    """Propose registered alternatives; all backups use the existing Pin logic."""
    ordinary={c.move.need:c for c in rows if not c.backup}
    plays=list(s.book.options(s.h,4,s.x,remainder=True))
    assert plays and primary.move
    def simple(pair):
        m,left=pair
        if m.need in ordinary and m.value==ordinary[m.need].move.value:
            return ordinary[m.need]
        free=bool(s.book.tail(left))
        return Choice('Block' if free else 'Contest',0.,m,free=free,quality=float(free))
    strong=simple(plays[0])
    ready=next((simple(pair) for pair in plays if s.book.tail(pair[1])),strong)
    pins=[c for c in rows if c.backup]
    pin=max(pins,key=lambda c:(c.after,c.backup.value,c.free,c.cover,c.move.value),default=ready)
    def preserve(pair):
        m,left=pair
        return (bool(s.book.tail(left)),high(left),faces(left),-kkj_gap(left),m.value)
    saving=simple(max(plays,key=preserve))
    return primary,strong,ready,pin,saving

CONTEXT=('other_cards','other_drew','materials','i_drew','height','field_rank','band',
         'key_out','faces_out','j_out','joker_out','lead_pairs','lead_low',
         'my_high','my_faces','my_gap','my_57','my_tail','pool_high','pool_faces',
         'free','only','guard','shift','base_score','base_pred','base_prior',
         'separate','backups','has_finish','lead_head','lead_end','lead_odd',
         'lead_prime_faces','my_odd','both_high','both_j','both_faces')
CONTEXT+=tuple(f'{tag}_{i}' for tag in ('visible','own') for i in range(14))
MOVE=('strength','rank','height','band','gap','cost','high_used','faces_used',
      'k_left','x_left','j_left','gap_left','faces_left','high_left','cut_left',
      'ready','tail_len','backup','backup_rank','backup_ready','counter','guard',
      'guard_spread','gap_free','unopposed','is_peak','near_peak','same_main','same_ready',
      'face_ratio','odd_left','lead_jump','backup_high')+tuple('paid_'+str(i) for i in range(14))
FIELDS=CONTEXT+tuple(f'{a}_{f}' for a in ARMS for f in MOVE)
assert len(set(FIELDS))==len(FIELDS)


def facts(s,choices,best,d):
    """One row per opportunity. Never expose later play, suit or card identifiers."""
    check()
    h=s.h
    v=counts(s.reserve)
    table=s.book.tables[4].values
    def rank(x):return bisect_right(table,x)/len(table)
    def band(x):return bisect_right(sentry.BANDS[4],x)
    def odd(h):return sum(h[i] for i in (1,3,7,9))
    free,only,guard=sentry.measure(s,choices)
    main,strong,ready,_,_=choices
    text=str(s.x)
    row=[s.n,s.last==12,s.last-s.n-4,s.drawn,len(text),rank(s.x),band(s.x),
         high(v),faces(v),v[11],v[0],max(v),s.x<tactics.GATES[4],
         high(h),faces(h),kkj_gap(h),min(h[5],h[7]),bool(s.book.tail(h)),high(s.pool),faces(s.pool),
         free,only,guard[s.x],free-guard[s.x],d['score'],d.get('pred',0.),best.prior,
         len(set(map(key,choices))),any(c.backup for c in choices),ready.free,
         int(text[:2]),int(text[-1]),odd(v),v[2]+v[3]+v[5]+v[7],odd(h),high(h)+high(v),
         h[11]+v[11],faces(h)+faces(v),*v,*h]
    assert len(row)==len(CONTEXT)
    for c in choices:
        m=c.move
        y=m.value
        left=subtract(h,m.need)
        tail=s.book.tail(left)
        back=c.backup
        counter=guard[y]
        block=min(counter,guard[back.value]) if back else counter
        top=strong.move.value
        row.extend([y>=tactics.TRUMPS[4],rank(y),len(str(y)),band(y),rank(y)-rank(s.x),m.used_count,
                    high(m.need),faces(m.need),left[13],left[0],left[11],kkj_gap(left),faces(left),
                    high(left),min(left[5],left[7]),bool(tail),len(tail or ()),bool(back),
                    rank(back.value) if back else 0, bool(back and s.book.tail(subtract(left,back.need))),
                    counter,block,counter-block,free-block,(1.-counter)*bool(tail),y==top,
                    rank(top)-rank(y),key(c)==key(main),key(c)==key(ready),faces(left)/max(1,sum(left)),
                    odd(left),len(str(y))-len(text),high(back.need) if back else 0,*m.need])
    assert len(row)==len(FIELDS)
    return [round(float(x),6) for x in row]


def propose(s,rows,primary,best,d,mode):
    assert best.kind=='Refill' and all(c.move for c in rows)
    choices=options(s,rows,primary)
    from . import harbor
    from .lagoon import infer
    if mode=='pier':return harbor.propose(s,choices,best,d,mode)
    assert mode=='pier/Sound44'
    alt=harbor.alternatives(s,choices)[0]
    choices=(*choices[:3],alt,choices[4])
    x=facts(s,choices,best,d)
    idx,info=infer('Sound44',x)
    trace=dict(counterfactual='four',mode=mode,original='Refill',before_score=d['score'],**info)
    trace.update(response=ARMS[idx] if idx is not None else 'refill',changed=idx is not None)
    return (choices[idx] if idx is not None else None),trace
