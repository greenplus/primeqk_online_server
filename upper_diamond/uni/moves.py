"""Rank multiset index for registered knowledge. Only natural-first spellings."""
from functools import lru_cache
from threading import Lock
from upper_diamond.opening_master import counts, Move
from upper_diamond.master_budget import check
from upper_diamond.tamago_moves import catalog


def assign(plain, h):
    """The caller has already checked feasibility. Spend natural ranks first."""
    left = list(h)
    physical = None
    for i, r in enumerate(plain.physical):
        if left[r]:
            left[r] -= 1
        else:
            if physical is None:
                physical = list(plain.physical)
            physical[i] = 0
            left[0] -= 1
    return plain if physical is None else Move(plain.template, tuple(physical), counts(physical))


def natural(t, h):
    plain = Move(t, t.ranks, counts(t.ranks))
    return assign(plain, h) if h[0] else plain


def add_finishes(index, plain):
    # An exact finish consumes all physical cards, including materials.
    # First replace any excess above four per rank, then optionally pay
    # one or two more ranks with X. A literal zero always consumes an X.
    need = bytearray(plain.need)
    ranks = [r for r in range(1, 14) if need[r]]
    for r in ranks:
        if need[r] > 4:
            need[0] += need[r] - 4
            need[r] = 4
    if need[0] > 2:
        return
    index.setdefault(bytes(need), plain)
    if need[0] == 2:
        return
    need[0] += 1
    for i, rank in enumerate(ranks):
        need[rank] -= 1
        index.setdefault(bytes(need), plain)
        if need[0] == 1:
            need[0] = 2
            for other in ranks[i:]:
                if need[other]:
                    need[other] -= 1
                    index.setdefault(bytes(need), plain)
                    need[other] += 1
            need[0] = 1
        need[rank] += 1


class Book:

    def __init__(self, book):
        self.base = book
        self.tables = book.tables
        self.plain = {}
        self.ends = {}
        for width, table in self.tables.items():
            moves = tuple(Move(t, t.ranks, counts(t.ranks)) for t in table.templates)
            self.plain[width] = moves
            # Original finish ordering: first width, then highest set bit.
            for move in reversed(moves):
                add_finishes(self.ends, move)

    def options(self, h, w, above=None, limit=None, *, remainder=False):
        """Assign natural cards first, optionally retaining the unspent counts."""
        check()
        if w not in self.tables or w > sum(h):
            return
        table = self.tables[w]
        bits = table.valid(h, above)
        moves = self.plain[w]
        seen = set()
        while bits:
            i = bits.bit_length() - 1
            bits ^= 1 << i
            m = moves[i]
            if m.template.value == 1729:
                continue
            # A fixed hand minus the remaining counts identifies the exact
            # cost, including X substitutions in the materials. Delay Move
            # construction until the first spelling at each cost is known.
            physical = None
            if h[0]:
                left = list(h)
                for pos, rank in enumerate(m.physical):
                    if left[rank]:
                        left[rank] -= 1
                    else:
                        if physical is None:
                            physical = list(m.physical)
                        physical[pos] = 0
                        left[0] -= 1
                key = tuple(left)
            else:
                key = m.need
            if key in seen:
                continue
            seen.add(key)
            if physical is not None:
                m = Move(m.template, tuple(physical), counts(physical))
            if remainder:
                if not h[0]:
                    # The match mask already ensures every rank fits.
                    left = list(h)
                    for rank in m.physical:
                        left[rank] -= 1
                    key = tuple(left)
                yield m, key
            else:
                yield m
            if limit and len(seen) >= limit:
                break

    def finish(self, h):
        plain = self.ends.get(bytes(h))
        if plain and h[0]:
            return assign(plain, h)
        return plain

    @lru_cache(60000)
    def tail(self, h):
        if (end := self.finish(h)):
            return (end,)
        if (not h[5]) + (not h[7]) <= h[0] and sum(h) > 2:
            left = list(h)
            left[5 if h[5] else 0] -= 1
            left[7 if h[7] else 0] -= 1
            if (line := self.tail(tuple(left))):
                return (natural(self.cut57(), h), *line)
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
        for m, left in self.options(h, w, above, limit, remainder=True):
            if not sum(left):
                yield (m,)
            elif (tail := self.tail(left)):
                yield (m, *tail)

    def strongest(self, h, w, above=None):
        return next(self.options(h, w, above, 1), None)


@lru_cache(4)
def index(c):
    return Book(c)

# Concurrent cold starts must not build duplicate large indexes.
_book_lock = Lock()


def getbook(p, r):
    with _book_lock:
        return index(catalog(p, r))
