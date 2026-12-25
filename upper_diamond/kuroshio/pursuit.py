"""Respond and keep initiative against opponents holding a prepared finish.
The next lead is recomputed from current public information after a pass.
"""
from time import perf_counter
import cpu_player as cpu
from upper_diamond.master_budget import CURRENT
from upper_diamond.opening_master import hand_counts, subtract
from upper_diamond.public_control import initial_resources
from upper_diamond.move_safety import special_exposed
from .moves import getbook, play
from . import initiative as op


def draw(p, label):
    p.master_maguro_reason = p.diamond_last_route_kind = label
    return cpu.CpuAction('draw')


def now(p, r, label, m):
    left = subtract(hand_counts(p.hand), m.need)
    p.master_maguro_chase = left if sum(left) else None
    return play(p, r, label, [m])


def answer(p, r):
    h, b = (hand_counts(p.hand), getbook(p, r))
    w, x = (len(r.field), int(r.last_number))
    options = list(b.options(h, w, x, 100))
    if not options:
        if r.deck and (not r.has_drawn):
            p.master_maguro_chase = h
            return draw(p, 'Race-draw')
        return
    # Don't overlook an immediate win on a composite.
    for m in options:
        if m.need == h:
            return play(p, r, 'Race-win', (m,))
    best = options[0]
    if w == 1 and h[0]:
        best = next((m for m in options if m.cut), best)
    resources = initial_resources(p, r)
    if resources is None:
        return
    pool, n, queue, _ = resources
    power = op.Replies(b, pool, n, queue, 72)
    if sum(h) <= 13:
        line = max(op.plans(b, h, n, power, only=w, above=x), key=lambda l: l.key, default=None)
        if line and (line.kind == 'End' or line.coverage >= 0.84):
            return op.launch(p, r, line)
    else:
        line = None
    if r.deck and (not r.has_drawn):
        p.master_maguro_chase = h
        return draw(p, 'Race-draw')
    if line and line.coverage >= max(0.08, 0.47 * power.coverage(best)):
        return op.launch(p, r, line)
    # Estimate which reply can keep the initiative through the next empty field.
    # A nonzero reply estimate does not prove the opponent cannot win.
    deadline = min(CURRENT.get().search_deadline - 0.2, perf_counter() + 0.19)
    strongest = power.coverage(best)
    score = -1.0
    for m in options:
        if perf_counter() >= deadline:
            break
        safe = power.coverage(m)
        if safe < 0.46 * strongest or special_exposed(m):
            continue
        left = subtract(h, m.need)
        # Reuse the same sampled opponent for this quick ordering only.
        end = b.tail(left)
        pair = two(b, left, n, power, deadline) if not end else None
        value = 1.0 if end else pair[0] if pair else 0.1
        grade = safe * (0.3 + 0.7 * value) + 0.01 * op.kx(left)
        if grade > score:
            best, score = (m, grade)
        if grade >= 1.0:
            break
    return now(p, r, 'Race-reply', best)


def two(b, h, n, power, deadline):
    total = sum(h)
    best = None
    for w in range(min(total - 1, 25), 0, -1):
        if perf_counter() >= deadline:
            break
        for seq in b.sets(h, w, limit=110):
            if special_exposed(seq[0]):
                continue
            v = power.coverage(seq[0])
            if not best or v > best[0]:
                best = (v, seq)
                if v == 1:
                    return best
            break
    return best


def close(p, r, power=None, send=now):
    h, b = (hand_counts(p.hand), getbook(p, r))
    if (seq := b.tail(h)):
        return play(p, r, 'Race-finish', seq)
    resources = initial_resources(p, r)
    if resources is None:
        return
    pool, n, queue, _ = resources
    power = power or op.Replies(b, pool, n, queue, 80)
    total = sum(h)
    deadline = min(CURRENT.get().search_deadline - 0.3, perf_counter() + 0.6)
    direct = two(b, h, n, power, deadline)
    score, seq = direct or (-1, None)
    if score >= 0.94:
        return send(p, r, 'Race-two', seq[0])
    if total <= 13:
        # A pass-proof pair plus a re-entry cover when they challenge.
        for w in range(1, 6):
            if perf_counter() >= deadline:
                break
            for m, c, tail, free in op.plants(b, h, w):
                if not free:
                    continue
                v = power.coverage(m, c)
                if v > score:
                    score, seq = (v, (m, *free))
    # Find a three-part exit reducing exposure to short replies.
    reserve = None
    for width in range(min(total - 2, 24), 0, -1):
        if score >= 0.985 or perf_counter() >= deadline:
            break
        for m in b.options(h, width, limit=45):
            if perf_counter() >= deadline:
                break
            if m.used_count > total - 2 or special_exposed(m):
                continue
            left = subtract(h, m.need)
            v = power.coverage(m)
            rank = (v, -max(0, sum(left) - 10), op.kx(left), m.used_count)
            if reserve is None or rank > reserve[0]:
                reserve = (rank, m)
            if v * 0.99 <= score:
                continue
            pair = two(b, left, n, power, deadline)
            if not pair:
                continue
            estimate = 0.99 * v * pair[0]
            if estimate > score:
                score, seq = (estimate, (m, *pair[1]))
            if score >= 0.985:
                break
    if score < 0.6 and r.deck and (not r.has_drawn) and (score < 0.24 or total >= 12 or (not seq)):
        p.master_maguro_chase = h
        return draw(p, 'Race-improve')
    if seq:
        return send(p, r, 'Race-run', seq[0])
    if reserve:
        return send(p, r, 'Race-press', reserve[1])
    return None
