"""Kuroshio 3. Compare a protected lead, a challenged offer and recovery.

The apparent win percentages below are decision weights, not empirical
guarantees. Opponent worlds are generated only from public rank counts.
"""
from time import perf_counter
import cpu_player as cpu
from upper_diamond.master_budget import CURRENT
from upper_diamond.opening_master import hand_counts, subtract
from upper_diamond.public_control import initial_resources, choose_public_control
from upper_diamond.move_safety import special_exposed
from .moves import getbook, play
from . import initiative as op
from . import pursuit
from . import current


def projection(b, h, pool, n, queue, score, stop):
    """We reclaimed the lead with a weak 2-part finish. Compare one draw."""
    mass = seen = 0
    total = 0.0
    if not queue:
        return False
    weights = pool if queue[0] is None else tuple((int(k == queue[0]) for k in range(14)))
    mass = sum(weights)
    hurdle = mass * (score + 0.035)
    for k, count in enumerate(weights):
        if not count:
            continue
        if perf_counter() >= stop:
            return False
        after = current.augment(h, k)
        if b.tail(after):
            value = 1.0
        else:
            rest = pool if queue[0] is not None else pool[:k] + (count - 1,) + pool[k + 1:]
            sample = op.Replies(b, rest, n, queue[1:], 44)
            q = pursuit.two(b, after, n, sample, stop)
            value = q[0] if q else 0.14
        total += count * value
        seen += count
        if total + mass - seen <= hurdle:
            return False
        if total > hurdle:
            return True
    return total > hurdle


def lead(p, r):
    """If a pass gave the lead back, protect any winning line first."""
    if (a := choose_public_control(p, r)):
        return a
    b, h = (getbook(p, r), hand_counts(p.hand))
    if (seq := b.tail(h)):
        return play(p, r, 'Race-finish', seq)
    if r.deck and (not r.has_drawn) and (sum(h) <= 12) and (z := initial_resources(p, r)):
        pool, n, queue, _ = z
        stop = min(CURRENT.get().search_deadline - 0.35, perf_counter() + 0.43)
        worlds = op.Replies(b, pool, n, queue, 88)
        pair = pursuit.two(b, h, n, worlds, stop)
        if pair and 0.24 <= pair[0] < 0.84 and projection(b, h, pool, n, queue, pair[0], stop):
            p.master_maguro_chase = h
            return pursuit.draw(p, 'Race-improve')
    return pursuit.close(p, r)


def contest(p, r, *, urgent=False):
    """A high answer with a further lead can beat a weak ready reply."""
    w, x = (len(r.field), int(r.last_number))
    h, b = (hand_counts(p.hand), getbook(p, r))
    if sum(h) > 13:
        return pursuit.answer(p, r)
    options = list(b.options(h, w, x, 140))
    if not options:
        if w <= 7 and r.deck and (not r.has_drawn):
            p.master_maguro_chase = h
            return pursuit.draw(p, 'Race-draw')
        return
    for m in options:
        if m.need == h:
            return play(p, r, 'Race-win', [m])
    z = initial_resources(p, r)
    if not z:
        return
    pool, n, queue, _ = z
    worlds = op.Replies(b, pool, n, queue, 104)
    line = max(op.plans(b, h, n, worlds, only=w, above=x), key=lambda q: q.key, default=None)
    if line and (line.kind == 'End' or line.coverage >= 0.85):
        return op.launch(p, r, line)
    if r.deck and (not r.has_drawn) and (not urgent or not line):
        p.master_maguro_chase = h
        return pursuit.draw(p, 'Race-draw')
    high = max((worlds.coverage(m) for m in options))
    stop = min(CURRENT.get().search_deadline - 0.24, perf_counter() + 0.36)
    best, score = (options[0], -1.0)
    # The next attack is made into the remainder of the hand that launched
    # the threat. Avoid assuming it is beatable just because we won the field.
    for m in options:
        if perf_counter() >= stop:
            break
        if special_exposed(m):
            continue
        safe = worlds.coverage(m)
        if safe < 0.44 * high:
            continue
        other = subtract(h, m.need)
        if b.tail(other):
            v = safe
        else:
            pair = pursuit.two(b, other, n, worlds, stop)
            chance = pair[0] if pair else 0.07
            v = safe * (0.16 + 0.76 * chance) + 0.012 * op.kx(other)
        if v > score:
            score, best = (v, m)
        if v >= 0.99:
            break
    if line and line.coverage + 0.025 >= score:
        return op.launch(p, r, line)
    return pursuit.now(p, r, 'Race-reply', best)


def react(p, r):
    if getattr(p, 'master_maguro_branch', None):
        if (a := current.keep(p, r, getbook(p, r), hand_counts(p.hand))):
            if a.kind == 'pass':
                p.master_maguro_waited = hand_counts(p.hand)
            return a
    old = getattr(p, 'master_maguro_chase', None)
    waited = getattr(p, 'master_maguro_waited', None)
    p.master_maguro_chase = p.master_maguro_waited = None
    h = hand_counts(p.hand)
    retry = old and (h == old or (r.has_drawn and sum(h) == sum(old) + 1 and (subtract(h, old) is not None)))
    if current.contact(p, r):
        if len(r.field) > 7 and (not getbook(p, r).strongest(h, len(r.field), int(r.last_number))):
            return
        if (a := choose_public_control(p, r)):
            return a
        return contest(p, r)
    if not retry:
        return
    if not r.field:
        return lead(p, r)
    if (seq := next(getbook(p, r).sets(h, len(r.field), int(r.last_number)), None)):
        return play(p, r, 'Race-back', seq)
    if waited == h and r.opponent_hand_count <= 9 and (not r.has_drawn):
        # A second pass is rarely free when the other player has just led
        # from a small hand. Check an actual known reply before breaking shape.
        m = getbook(p, r).strongest(h, len(r.field), int(r.last_number))
        if m:
            if (a := choose_public_control(p, r)):
                return a
            return contest(p, r, urgent=True)
    if sum(h) <= 13 and getbook(p, r).tail(h):
        p.master_maguro_waited = p.master_maguro_chase = h
        p.master_maguro_reason = p.diamond_last_route_kind = 'Race-wait'
        return cpu.CpuAction('pass')
    if r.opponent_hand_count <= 10 and len(r.field) <= 7:
        if (a := choose_public_control(p, r)):
            return a
        return contest(p, r)
