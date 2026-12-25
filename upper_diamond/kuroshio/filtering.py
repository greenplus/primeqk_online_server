"""Choose which ready leads to volunteer against an active responder."""
from time import perf_counter
from dataclasses import replace
from upper_diamond.master_budget import CURRENT
from upper_diamond.opening_master import hand_counts, subtract, CAPACITY, no_plan_action
from upper_diamond.kuroshio.moves import getbook
from upper_diamond.kuroshio import initiative as op, shoal, lagoon, current, bay


def adjusted(line, b, h, n, pool, samples):
    """Penalize a reply that leaves an immediate registered exit."""
    if line.kind != 'Ready' or line.lead.size not in (1, 2, 6):
        return line
    w = line.lead.size
    c = line.coverage
    if c >= 0.985:
        return line
    if n >= 22:
        return line if c >= 0.5 else None
    # A weak naked lead is unsafe even when the rival might decline it.
    required = 0.3 if w == 6 else 0.5
    if c < required:
        return None
    if not op.small(line.lead, h, n) and w != 6:
        return line
    if w == 6:
        ready = lagoon.direct_risk(b, pool, n, line.lead, samples)
        # Recovery after a reply is particularly rare if the opponent
        # already has a registered exit. Do not score a weak offer as safe.
        v = c + 0.11 * ready + 0.37 * max(0.0, 1.0 - c - ready)
    else:
        v = c + 0.21 * (1.0 - c)
    if v < 0.49 and c < 0.5:
        return None
    return replace(line, value=max(line.value, v), kind='Checked')


def pick(b, h, n, pool, samples):
    if (end := b.tail(h)):
        return op.Line(1.0, 'End', end, (), 1.0)
    worlds = op.Replies(b, pool, n, [None], samples)
    if n == 11:
        worlds.expanded = op.Replies(b, pool, 24, [None], samples)
    best = None
    for plan in op.plans(b, h, n, worlds):
        q = shoal.adjust(plan, h, n, worlds, 'safe')
        q = adjusted(q, b, h, n, pool, samples)
        if q and (not best or q.key > best.key):
            best = q
    return best


def lead(p, r):
    h, b, n = (hand_counts(p.hand), getbook(p, r), r.opponent_hand_count)
    pool = subtract(CAPACITY, h)
    q = pick(b, h, n, pool, 128)
    if q and q.value < bay.recovery(h, n):
        q = None
    if q and (not r.has_drawn) and (q.value < 0.96):
        stop = min(CURRENT.get().search_deadline - 0.4, perf_counter() + 1.55)
        mass = sum(pool)
        seen = 0
        total = 0.0
        for k, count in enumerate(pool):
            if not count:
                continue
            if perf_counter() >= stop:
                break
            after = current.augment(h, k)
            rest = pool[:k] + (count - 1,) + pool[k + 1:]
            drawn = pick(b, after, n, rest, 48)
            total += count * max(bay.recovery(after, n), drawn.value if drawn else 0.0)
            seen += count
            if total + mass - seen <= mass * (q.value + 0.02):
                break
        if seen == mass and total > mass * (q.value + 0.02):
            q = None
    if q:
        return op.launch(p, r, q)
    p.master_maguro_reason = p.diamond_last_route_kind = 'Expand' if r.has_drawn else 'Look'
    p.opening_master_phase = p.second_opening_master_phase = 'done'
    return no_plan_action(p, r)
