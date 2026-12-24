"""Construct intentionally unsuccessful recovery attempts without exposing extra trumps."""
from functools import cmp_to_key
from itertools import combinations
from time import perf_counter
import cpu_player as cpu
from .master_budget import CURRENT


def rank(c):
    return 0 if cpu.is_joker(c) else int(c['rank'])


def group(c):
    v = rank(c)
    return 0 if v in (0, 13) else 1 if v >= 10 else 2 if v in (1, 2, 5, 7) else 3


def frontier(bins, total, i):
    # Lexicographic order of the counts of K/X, T/J/Q, A/2/5/7.
    a, b, c, d = bins
    for j in range(max(0, total - i - len(c) - len(d)), min(len(b), total - i) + 1):
        for k in range(max(0, total - i - j - len(d)), min(len(c), total - i - j) + 1):
            yield (a[:i] + b[:j] + c[:k] + d[:total - i - j - k])


def value(c):
    return rank(c) or 13


def cmp(a, b):
    x, y = (str(value(a)), str(value(b)))
    return (x + y < y + x) - (x + y > y + x)


def bound(sel):
    return int(''.join((str(value(c)) for c in sorted(sel, key=cmp_to_key(cmp)))))


def expired(deadline):
    return deadline is not None and perf_counter() >= deadline


def stop_at(pl):
    b = CURRENT.get()
    limits = [getattr(pl, 'decision_hard_deadline', None), getattr(pl, 'decision_soft_deadline', None)]
    if b:
        limits.extend([b.search_deadline, b.total_deadline])
    return min((v for v in limits if v is not None), default=None)


def make(show, rest, above):
    show = sorted(show, key=cmp_to_key(cmp))
    v = bound(show)
    if v <= above:
        return
    ids = {c['card_id']: 13 for c in show if not rank(c)}
    # Two bases >= 2, no malformed expressions or accidental success.
    for x in (2, 3) if any((not rank(c) for c in rest)) else (2,):
        ids.update({c['card_id']: x for c in rest if not rank(c)})
        for order in (rest, rest[::-1]):
            for j in range(1, len(order)):
                parts = [order[:j], order[j:]]
                a, b = (cpu.composite_practice_cards_number(t, ids) for t in parts)
                if min(a, b) >= 2 and a * b != v:
                    return cpu.composite_practice_all_out_payload(show, parts, ids)
    # Equality is rare. Try the next smaller visible numbers as well.
    for i in range(1, len(show)):
        if value(show[i - 1]) != value(show[i]):
            s = show.copy()
            s[i - 1], s[i] = (s[i], s[i - 1])
            z = cpu.composite_practice_cards_number(s, ids)
            if above < z < v:
                for j in range(1, len(rest)):
                    parts = [rest[:j], rest[j:]]
                    a, b = (cpu.composite_practice_cards_number(t, ids) for t in parts)
                    if min(a, b) >= 2 and a * b != z:
                        return cpu.composite_practice_all_out_payload(s, parts, ids)


def construct(hand, width, above, deck, deadline=None):
    """Use only own cards, public field and deck count. Never peek at deck contents."""
    n = len(hand)
    if not deck or deck > n:
        return (None, 'outside')
    if width < 1 or width + 2 > n:
        return (None, 'capacity')
    ordered = sorted(hand, key=lambda c: (value(c), rank(c)), reverse=True)
    if bound(ordered[:width]) <= above:
        return (None, 'field')
    bins = [[c for c in ordered if group(c) == j] for j in range(4)]
    for kx in range(len(bins[0]) + 1):
        limit = [c for c in ordered if group(c) != 0] + bins[0][:kx]
        if len(limit) < max(width + 2, deck) or bound(sorted(limit, key=value, reverse=True)[:width]) <= above:
            continue
        for total in range(max(width + 2, deck, kx), len(limit) + 1):
            for exposed in frontier(bins, total, kx):
                if expired(deadline):
                    return (None, 'budget')
                pool = sorted(exposed, key=value, reverse=True)
                if bound(pool[:width]) <= above:
                    continue
                q = make(pool[:width], pool[width:], above)
                if q:
                    return (q, 'generated')
                # A cannot be a one-card base. Reallocate physical cards only
                # inside this visibility tier, without losing deck reach.
                if total - width <= 3:
                    for ids in combinations(range(total), total - width):
                        if expired(deadline):
                            return (None, 'budget')
                        mats = [pool[i] for i in ids]
                        if sum((rank(c) != 1 for c in mats)) < 4 - len(mats):
                            continue
                        q = make([c for i, c in enumerate(pool) if i not in ids], mats, above)
                        if q:
                            return (q, 'generated')
    return (None, 'no-expression')


def expression(c):
    """Numerical expression, invariant under X -> natural normalization."""
    if not c or c['kind'] != 'composite':
        return None
    values = iter(c['composite_assigned_numbers'])
    ranks = {x['card_id']: x['rank'] for x in c['consume_cards']}
    terms = []
    for token in c['composite_tokens']:
        if token['kind'] == 'op':
            terms.append(token['op'])
        else:
            terms.append(ranks[token['card_id']] or int(next(values)))
    return (c['ranks'], tuple(terms))


def intentional(player, candidate):
    """Distinguish a constructed mismatch from an actual KK declaration."""
    return expression(candidate) in getattr(player, 'master_maguro_declared', ())


def reshape(player, room, base, *, recovery):
    if len(room.deck) > len(player.hand):
        return base
    deadline = stop_at(player)
    payload, _ = construct(player.hand, len(room.field), int(room.last_number), len(room.deck), deadline)
    if not payload or expired(deadline):
        return base
    candidate = cpu.diamond_candidate_from_action(cpu.CpuAction('play_composite', payload))
    if not hasattr(player, 'master_maguro_declared'):
        player.master_maguro_declared = set()
    player.master_maguro_declared.add(expression(candidate))
    # Only an extra generated attempt after drawing can be deferred. The
    # ordinary search may still find a finish or a protected continuation.
    pending = getattr(player, 'master_maguro_deferred', None)
    if recovery and not base and room.has_drawn and pending is not None:
        pending.append(payload)
        return None
    return payload


def with_deferred_recovery(player, room, fallback, selector):
    from .kappa_recovery import commit
    player.master_maguro_deferred = []
    try:
        action = selector(player, room, fallback)
        pending = player.master_maguro_deferred
        if pending and action.kind == 'pass' and player.diamond_last_certainty != 'certain':
            return commit(player, room, 'kx', 'all-out', cpu.CpuAction('play_composite', pending[-1]))
        return action
    finally:
        player.master_maguro_deferred = None
