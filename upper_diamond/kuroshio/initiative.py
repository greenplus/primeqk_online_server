"""Search openings from both ends: pass-to-finish, rally-to-finish, or both.
Power is sampled exclusively from public rank counts. These are estimates.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from random import Random
from upper_diamond.opening_master import counts, subtract
from upper_diamond.master_budget import check
from upper_diamond.move_safety import special_exposed
from .moves import play
INFINITY = 10 ** 55


class Replies:
    """Common hypothetical holdings across widths. Explicit unknown/known next draw."""

    def __init__(self, book, pool, n, queue, samples=96):
        self.book = book
        deck = [i for i, k in enumerate(pool) for _ in range(k)]
        rng = Random(443099)
        self.worlds = []
        for i in range(samples):
            z = rng.sample(deck, n + int(bool(queue) and queue[0] is None))
            if queue and queue[0] is not None:
                z.append(queue[0])
            self.worlds.append(counts(z))
        self.cache = {}

    def power(self, w):
        if w not in self.cache:
            check()
            t = self.book.tables[w]

            def maximum(h):
                if w == 1 and h[0]:
                    return INFINITY
                bits = t.match(h)
                return t.values[bits.bit_length() - 1] if bits else 0
            self.cache[w] = sorted((maximum(h) for h in self.worlds))
        return self.cache[w]

    def coverage(self, m, counter=None):
        if m.cut:
            return 1.0
        vals = self.power(m.size)
        if counter and (counter.cut or counter.value > m.value):
            return 1.0 if counter.cut else bisect_left(vals, counter.value) / len(vals)
        return bisect_right(vals, m.value) / len(vals)


def kx(h):
    return h[0] + h[13]


def recovery_value(h, n):
    # Rough strength categories, used to favor expansion with high K/X.
    if n >= 22:
        return (0.25, 0.34, 0.57, 0.77, 0.9)[min(4, kx(h))]
    return (0.4, 0.53, 0.7, 0.82, 0.91)[min(4, kx(h))]


def small(m, h, n):
    # Short two-part leads. No change to the generator of unregistered numbers.
    left = sum(h) - m.used_count
    return (m.size in (1, 2) or (n == 11 and m.size == 6)) and left >= 6 and (not special_exposed(m)) and (not m.cut)


@dataclass(frozen=True)
class Line:
    value: float
    kind: str
    seq: tuple
    after_pass: tuple = ()
    coverage: float = 0.0

    @property
    def lead(self):
        return self.seq[0]

    @property
    def key(self):
        m = self.lead
        return (self.value, self.coverage, self.kind == 'Both', self.kind == 'Ready', -len(self.seq), m.size, m.value)


def plants(b, h, w, above=None):
    """Search the strongest reply first, then its disjoint lead, allowing a new X assignment."""
    total = sum(h)
    if 2 * w >= total or w > 5:
        return
    leads = list(b.options(h, w, above))
    if not leads:
        return
    # Include counters that require a newly available X substitution after the lead.
    candidates = []
    for lead in leads:
        if lead.cut or special_exposed(lead):
            continue
        rest = subtract(h, lead.need)
        if sum(rest) <= w:
            continue
        free = b.tail(rest)
        for counter in b.options(rest, w, lead.value):
            if special_exposed(counter):
                continue
            if w == 1 and (not counter.cut):
                continue
            if w == 2 and counter.value < 1213:
                continue
            if w == 3 and counter.value < 50000:
                continue
            if w == 4 and counter.value < 1000000:
                continue
            if not (end := b.tail(subtract(rest, counter.need))):
                continue
            candidates.append((lead, counter, end, free))
            break
    yield from candidates


def plans(b, h, n, power, *, attack=0, above=None, only=None):
    # 'attack' determines the appetite for short offers. Always compute live coverage.
    if not only and (end := b.tail(h)):
        yield Line(1.0, 'End', end, (), 1.0)
        return
    for w in [only] if only else (9, 8, 7, 10, 6, 5, 4, 3, 2, 1, 11):
        if w > sum(h):
            continue
        for seq in b.sets(h, w, above):
            m = seq[0]
            if len(seq) == 1 or m.cut:
                yield Line(1.0, 'End', seq, (), 1.0)
                return
            if special_exposed(m):
                continue
            cover = power.coverage(m)
            # A long legal reply can still be beaten by a successful HNP.
            chance = cover * (0.9 if n == 11 and w >= 8 else 1.0)
            value = chance + (1 - chance) * (0.13 if w <= 6 else 0.06)
            yield Line(value, 'Ready', seq, seq[1:], cover)
            if not only and attack and small(m, h, n):
                yield Line(max(value, attack), 'Offer', seq, seq[1:], cover)
            # Sorted strongest-first, except for composite material costs.
            if sum(h) - m.used_count >= 6 or w >= 7:
                break
        for m, c, end, free in plants(b, h, w, above):
            cover = power.coverage(m, c)
            if free:
                # Can finish on both a pass and a successful counter.
                value = cover + (1.0 - cover) * 0.12
                yield Line(value, 'Both', (m, c, *end), free, cover)
            elif not only and cover >= 0.55:
                # After a penalty the very same trump may face 24 or more cards.
                pop = power if n >= 22 else power.expanded
                defend = pop.coverage(c)
                value = min(cover, 0.35 * cover + 0.65 * defend)
                yield Line(value, 'Relay', (m, c, *end), (), cover)


def launch(p, r, plan):
    p.master_maguro_branch = (plan.seq[1:], plan.after_pass) if len(plan.seq) > 1 else None
    p.master_maguro_detail = {'value': round(plan.value, 4), 'coverage': round(plan.coverage, 4), 'width': plan.lead.size, 'kind': plan.kind}
    return play(p, r, plan.kind, [plan.lead])
