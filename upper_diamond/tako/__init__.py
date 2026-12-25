"""Tako after both opening 12-card attempts fail (Narwhal 24 V7).

Only the masked player snapshot and public information can enter the selector.
A third visit in 32 turns triggers up to 12 leads prioritizing registered moves.
"""
from hashlib import sha256
import cpu_player as cpu
from upper_diamond import master_combined, kappa_recovery as recovery
from upper_diamond.public_control import initial_resources, legal
from upper_diamond.opening_master import bind_move, hand_counts
from upper_diamond.tamago_moves import catalog
from upper_diamond.master_budget import check
from . import _v, _table as flow
from ._mark import action


def verify_knowledge(player):
    """Call once for the configured seat, outside the decision clock."""
    primes = sorted(map(str,player.registered_primes))
    composites = sorted(map(str,player.registered_composites))
    vals = sha256(repr((primes,composites)).encode()).hexdigest()
    entries = sha256(repr(player.registered_composite_entries).encode()).hexdigest()
    if (len(primes),len(composites),vals,entries) != (
        1420,130,
        'de8a4a006122c1ffe326bdfa0359dbe9135ce1df62cd94e0a0fd32ff1b215b77',
        '14c0b45508ef951e32da8a5cdbb9bb36572aea809e9b07450f3756fa643bdc9a'
    ):
        raise ValueError('Narwhal 24 requires the tested Maguro knowledge profile')
    return True

def remember(p,r):
    if r.has_drawn or r.field or r.reserve:return 0
    pool,n,q,res=initial_resources(p,r)
    # A complete rank signature can be computed from a masked snapshot.
    sig=(hand_counts(p.hand),pool,n,q,res,bool(r.reverse_order))
    now=r.completed_turns
    history=getattr(p,'master_narwhal_history',()) or ()
    # A one-card IN can return the lead without incrementing completed_turns.
    # Equal counters are consecutive real decisions and must not erase history.
    if history and history[-1][0]>now:history=()
    history=tuple((t,k) for t,k in history[-31:] if 0<=now-t<=32)
    same=1+sum(k==sig for t,k in history)
    p.master_narwhal_history=history+((now,sig),)
    p.master_narwhal_visits=same
    return same

def leave(p,r,fb):
    assert not r.field and not r.reserve
    check()
    (score,line,label,info),(_,_,_,q,_)=flow.assess(p,r,_v.VERSIONS["V"])
    p.master_maguro_detail=dict(score=score,line=[m.summary() for m in line],
        repeat=p.master_narwhal_visits,choice=label,guard='commit-12',
        lock_left=p.master_narwhal_commit,**info)
    if (line and line[0].size==1 and sum(line[0].need)<len(p.hand)
            and not r.has_drawn and len(q)==1 and q[0] is not None and p.master_narwhal_visits>=3):
        # Several single-card turns can return the same lone prime forever.
        # When there is no planned finish, also expose a multi-card lead:
        # it changes the next stock and gives the opponent a real response.
        z=flow.solver(catalog(p,r),bool(r.reverse_order))
        hand=hand_counts(p.hand)
        if label not in ('finish','control') or len(p.hand)<=9:
            for w in range(min(len(p.hand),25),1,-1):
                ids=(flow.I*5)()
                k=z.lib.counters(flow.pack(hand),w,0,ids,5)
                choices=[flow.natural(z.templates[i],hand) for i in ids[:k]]
                m=next((x for x in choices if not x.cut),None)
                if m:
                    line=[m]
                    p.master_maguro_detail.update(line=[m.summary()],pivot=True)
                    break
    if line:
        m=line[0]
        assert legal(m,r)
        cand=bind_move(m,p.hand)
        assert cand
        a=recovery.commit(p,r,'n','leave-cycle',cpu.candidate_to_action(cand),candidate=cand)
        return action(p,r,'leave-cycle',a)
    # No registered option. Try the visible top once. If even this is
    # insufficient, concede the lead instead of refilling the previous hand.
    if (not r.has_drawn and len(q)==1 and q[0] is not None
            and p.master_narwhal_visits>=3):
        # Drawing the stock only to play back that exact card can loop
        # even though no unassisted registered lead exists. Yield once.
        # If they immediately pass back without changing the position,
        # leave the ordinary untested one-shot attempt to the host.
        p.master_maguro_detail['empty_repeat']=True
        if p.master_narwhal_visits>=4:
            a=recovery.all_out(p,r,'n',inside_selector=False)
            if a:return action(p,r,'allout',a)
        return action(p,r,'pass',cpu.CpuAction('pass'))
    if q and not r.has_drawn:return action(p,r,'draw',cpu.CpuAction('draw'))
    return action(p,r,'pass',cpu.CpuAction('pass'))

def choose(p, r, fallback):
    """Run either the ordinary V search or its recurrence guard on one clock."""
    if r.players or any(card is not None for card in r.deck):
        raise ValueError("Tako requires a masked server snapshot")
    if p.master_maguro_variant != "V7" or p.cpu_key != cpu.MASTER_MAGURO_CPU_KEY:
        raise ValueError("Unexpected Tako dispatch")
    p.master_maguro_variant = "V"
    try:
        if r.field or r.reserve:
            p.master_narwhal_commit = 0
        else:
            visits = remember(p, r)
            remaining = getattr(p, "master_narwhal_commit", 0)
            if visits >= 3:
                remaining = 12
            elif not r.has_drawn:
                remaining = max(0, remaining - 1)
            p.master_narwhal_commit = remaining
        p.master_kappa_recovery_trace = []
        p.master_maguro_declared = set()
        p.master_maguro_mixed = ""
        p.master_maguro_mode = "T"
        p.master_maguro_turn = r.completed_turns
        p.last_decision_timed_out = False
        selector = leave if p.master_narwhal_commit else _v.select
        return master_combined.choose_combined(p, r, fallback, selector=selector)
    finally:
        p.master_maguro_variant = "V7"
