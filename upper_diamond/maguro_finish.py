"""Extra certified 9-card lead and control on a fully known, empty deck."""
from . import post_all_out_master as post
from .master_budget import check, CURRENT
from .public_control import numerical_bound
from .opening_master import CAPACITY, ZERO, hand_counts, subtract, Plan
from .move_safety import natural_sequence


def solve(s, held):
    """Only an empty deck, two uncoupled primes and an immediate or cut tail.
    The rival's first draw after a pass can add just the FIRST lead card.
    If they replied instead, the only drawable materials are their own.
    """
    check()
    n = s.opponent_count
    pool = subtract(CAPACITY, held)
    if pool is None or sum(pool) != n or n < 10 or (not s.moves) or s.timed_out:
        return
    bound = numerical_bound(pool, 9)
    trumps = [m for m in s.by_size[9] if m.template.kind == 'prime' and m.value > bound]
    if not trumps:
        return
    # Same-width immediate opposing composite finishes could preempt us.
    danger = -1
    for value, need, special in s.responses[9]:
        check()
        if (special or sum(need) == n) and post.resource_fits(need, pool):
            danger = max(danger, value if value else 10 ** 100)
    leads = [m for m in s.by_size[9] if m.template.kind == 'prime' and m.value > danger]
    cuts = [m for m in s.by_size[2] if m.is_57]
    bounds = {}
    for tr in sorted(trumps, key=lambda m: (-m.value, m.key)):
        check()
        left = subtract(held, tr.need)
        for lead in leads:
            check()
            if lead.value >= tr.value:
                continue
            tail = subtract(left, lead.need)
            if tail is None:
                continue
            first = lead.physical[0]
            if first not in bounds:
                more = list(pool)
                more[first] += 1
                bounds[first] = numerical_bound(tuple(more), 9)
            if bounds[first] >= tr.value:
                continue
            for cut in [None, *cuts]:
                check()
                rest = subtract(tail, cut.need) if cut else tail
                if rest is None:
                    continue
                heads = (lead, tr, cut) if cut else (lead, tr)
                finals = (None,) if rest == ZERO else s.by_need.get(rest, ())
                for last in finals:
                    check()
                    seq = heads + (last,) if last else heads
                    if not natural_sequence(held, seq):
                        continue
                    plan = Plan('certified_win', seq, 0, 'same_size_two_step_mate', 0, pass_tail=seq[1:])
                    detail = dict(before=bound, draw=bounds[first], first=first, ceiling=tr.value,
                                  finish_hazard=danger, values=[m.value for m in seq])
                    return plan, detail


def supplement(cpu, base, owner, trace):
    if not CURRENT.get() or not cpu.platinum_all_out_attempts:
        return owner, None
    result = solve(base, hand_counts(cpu.hand))
    if not result:
        return owner, None
    plan, detail = result
    trace.update(best=plan.summary(), ax=detail, certified_plans=1)
    trace['stage_results'].update(mate=plan.summary(), mate_count=1)
    return base, plan
