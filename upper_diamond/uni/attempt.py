"""The original single off-list attempt using the common generator."""
from itertools import combinations
import cpu_player as cpu
from upper_diamond import kappa_recovery
from upper_diamond.master_budget import check
from upper_diamond.opening_master import hand_counts
from upper_diamond.public_control import numerical_bound
from upper_diamond.kuroshio import initiative as op


def simple(p, kind, reason):
    p.master_maguro_reason = reason
    p.diamond_last_route_kind = 'O-'+reason
    p.diamond_last_certainty = 'heuristic'
    return cpu.CpuAction(kind)


def last_chance(p,r,b,h):
    """One ordinary HNP when the only alternative is conceding the lead.
    Select physical cards by remaining playability, never inspect primality.
    """
    w=len(r.field)
    if len(p.hand)<=w or r.last_play_kind!='prime':
        return simple(p,'pass','NoBlock')
    options=[]
    for keep in combinations(p.hand,len(p.hand)-w):
        rest=hand_counts(keep)
        tail=b.tail(rest)
        if not tail and r.opponent_hand_count>=w:
            continue
        cards=cpu.remaining_cards(p.hand,keep)
        ranks=hand_counts(cards)
        if numerical_bound(ranks,w)<=int(r.last_number):
            continue
        rank=(bool(tail),-len(tail or ()),op.kx(rest),sum(rest[10:]))
        options.append((rank,cards))
    # Same eligible X assignments and same random permutation implementation
    # as Diamond. Stop on the first legal spelling, even if it will fail.
    for _,cards in sorted(options,key=lambda t:t[0],reverse=True):
        check()
        assignments=cpu.diamond_hnp_joker_assignments(cards)
        p.rng.shuffle(assignments)
        for values in assignments:
            tokens=cpu.build_hnp_tokens(cards,[str(v) for v in values])
            z=cpu.choose_hnp_permutation(tokens,field_number=int(r.last_number),
                reverse_order=False,randbelow=p.rng.randrange)
            if z is None:
                continue
            cand=dict(kind='prime',number=z.number,cards=z.cards,
                      assigned_numbers=z.assigned_numbers)
            a=kappa_recovery.commit(p,r,'orca','hnp',cpu.candidate_to_action(cand),candidate=cand)
            p.diamond_last_route_kind='O-HNP'
            p.diamond_last_certainty='conditional'
            return a
    return simple(p,'pass','NoBlock')
