"""Rank multiset index for registered knowledge. Only natural-first spellings."""
from functools import lru_cache
from upper_diamond.opening_master import counts, subtract, Move
from upper_diamond.master_budget import check
from upper_diamond.tamago_moves import catalog
from upper_diamond.public_control import legal
from upper_diamond.maguro_opening import _play
from upper_diamond.move_safety import natural_sequence


@lru_cache(32768)
def requirements(t):
    return counts(t.ranks)


def natural(t, h):
    if t.kind == 'cut' or not h[0]:
        return Move(t, t.ranks, requirements(t))
    # A required literal 0 always costs one joker.
    need = requirements(t)
    if all((n <= k for n, k in zip(need, h))):
        return Move(t, t.ranks, need)
    left = list(h)
    physical = []
    for r in t.ranks:
        p = r if left[r] else 0
        left[p] -= 1
        physical.append(p)
    return Move(t, tuple(physical), counts(physical))


class Book:

    def __init__(self, book):
        self.base = book
        self.tables = book.tables
        self.ends = {n: [(t, t.by_length[n]) for t in self.tables.values() if t.by_length[n]] for n in range(1, 55)}

    def options(self, h, w, above=None, limit=None):
        check()
        if w not in self.tables or w > sum(h):
            return
        table = self.tables[w]
        bits = table.valid(h, above)
        seen = set()
        while bits:
            i = bits.bit_length() - 1
            bits ^= 1 << i
            t = table.templates[i]
            if t.value == 1729:
                continue
            m = natural(t, h)
            if m.need in seen:
                continue
            seen.add(m.need)
            yield m
            if limit and len(seen) >= limit:
                break

    @lru_cache(80000)
    def finish(self, h):
        for t, mask in self.ends.get(sum(h), ()):
            bits = mask & t.match(h)
            if bits:
                return natural(t.templates[bits.bit_length() - 1], h)

    @lru_cache(60000)
    def tail(self, h):
        if (end := self.finish(h)):
            return (end,)
        if h[5] + h[0] and h[7] + h[0] and (sum(h) > 2):
            cut = natural(self.cut57(), h)
            if (rest := subtract(h, cut.need)) and (line := self.tail(rest)):
                return (cut, *line)
        if h[0] and sum(h) > 1:
            if (line := self.tail((h[0] - 1,) + h[1:])):
                return (natural(self.cutx(), h), *line)

    @lru_cache(4)
    def cut57(self):
        return next((t for t in self.tables[2].templates if t.value == 57 and t.kind == 'prime'))

    @lru_cache(4)
    def cutx(self):
        return next((t for t in self.tables[1].templates if t.kind == 'cut'))

    def sets(self, h, w, above=None, limit=None):
        for m in self.options(h, w, above, limit):
            left = subtract(h, m.need)
            if not sum(left):
                yield (m,)
            elif (tail := self.tail(left)):
                yield (m, *tail)

    def strongest(self, h, w, above=None):
        return next(self.options(h, w, above, 1), None)


@lru_cache(4)
def index(c):
    return Book(c)


def getbook(p, r):
    return index(catalog(p, r))


def play(p, r, name, line):
    assert line and legal(line[0], r)
    from upper_diamond.opening_master import hand_counts
    assert natural_sequence(hand_counts(p.hand), line)
    p.master_maguro_reason = name
    return _play(p, r, name, list(line))
