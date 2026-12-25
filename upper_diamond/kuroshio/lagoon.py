"""Kuroshio 4. Cost of a reply that is also a ready finish.

An opponent that beats a six from 11 and still has a known finish need
not draw. Check this separately from its chance of beating the six at all.
"""
from random import Random
from upper_diamond.master_budget import check
from upper_diamond.opening_master import counts, hand_counts
from upper_diamond.public_control import initial_resources
from .moves import getbook
from . import initiative as op
from . import pursuit
from . import current


def direct_risk(b, pool, n, m, samples):
    """Fraction with a registered answer AND a remaining finish, before or after one draw."""
    held = [k for k, nrank in enumerate(pool) for _ in range(nrank)]
    rollout = Random(443099)
    danger = 0
    for j in range(samples):
        check()
        ranks = rollout.sample(held, n + 1)
        for hand in (counts(ranks[:-1]), counts(ranks)):
            if next(b.sets(hand, m.size, m.value, limit=75), None):
                danger += 1
                break
    return danger / samples


def recovery(h, n):
    # Retaining K and X is useful in long games. Some T/J/Q strengthen the
    # remaining trumps. Discount isolated extra faces to avoid sharp cutoffs.
    v = op.recovery_value(h, n)
    faces = sum(h[10:13])
    boost = max(-1, min(1, (faces - 2.5) / 1.5))
    return v + boost * (0.035 if n == 11 else 0.045)


def retry(p, r):
    """A second opposing lead into our held finish can be the last chance."""
    held = getattr(p, 'master_maguro_waited', None)
    if not held or r.reverse_order or r.has_drawn or (not r.field) or (not r.deck) or (r.opponent_hand_count > 6) or (hand_counts(p.hand) != held):
        return
    b = getbook(p, r)
    w, x = (len(r.field), int(r.last_number))
    if b.strongest(held, w, x):
        return
    z = initial_resources(p, r)
    if not z or not z[2] or z[2][0] is not None:
        return
    # Falling behind costs more than disturbing our one-move finish here.
    if any((n and next(b.sets(current.augment(held, k), w, x), None) for k, n in enumerate(z[0]))):
        p.master_maguro_chase = held
        p.master_maguro_waited = None
        return pursuit.draw(p, 'Last-draw')
