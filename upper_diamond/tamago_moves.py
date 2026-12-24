"""Rank-only move search for Tamago. No game or player state is cached."""
from bisect import bisect_right
from functools import lru_cache

from .master_budget import check
from .move_safety import natural_sequence, uses_spare_natural
from .opening_master import counts, physically_possible, subtract
from .post_all_out_master import knowledge_key
from .public_control import realizations, templates_by_size

SIX_QJ = 61211
KKJ = 131311


def kkj_gap(hand):
    """Missing physical cards for KKJ after allocating jokers."""
    return max(0, max(0, 2 - hand[13]) + max(0, 1 - hand[11]) - hand[0])


class Table:
    """Bit i represents the i-th template in ascending numeric order."""

    def __init__(self, templates):
        self.templates = sorted(templates, key=lambda t: t.value)
        self.values = [t.value for t in self.templates]
        self.required = [[0] * 32 for _ in range(14)]
        self.by_length = [0] * 55
        for i, template in enumerate(self.templates):
            bit = 1 << i
            for rank, n in enumerate(counts(template.ranks)):
                self.required[rank][n] |= bit
            self.by_length[len(template.ranks)] |= bit
        self.at_most = [[sum(row[:n + 1]) for n in range(5)] for row in self.required]

    @lru_cache(4096)
    def match(self, hand):
        # Track templates requiring zero, one or two jokers after each rank.
        jokers = hand[0]
        zero, one, two = self.required[0][:3]
        for rank in range(1, 14):
            n = hand[rank]
            fits = self.at_most[rank][n]
            need = self.required[rank]
            if jokers == 2:
                two = (two & fits) | (one & need[n + 1]) | (zero & need[n + 2])
            if jokers:
                one = (one & fits) | (zero & need[n + 1])
            zero &= fits
        return zero | (one if jokers else 0) | (two if jokers == 2 else 0)

    def valid(self, hand, above):
        bits = self.match(hand)
        if above is None:
            return bits
        mask = -1 << bisect_right(self.values, above)
        if self.values[0] == 0:
            mask |= 1
        return bits & mask


class Catalog:
    def __init__(self, knowledge):
        groups = {}
        for templates in templates_by_size(knowledge).values():
            for template in templates:
                groups.setdefault(len(template.visible), []).append(template)
        self.tables = {n: Table(groups[n]) for n in sorted(groups)}

    def moves(self, hand, width, above=None, limit=100):
        table = self.tables.get(width)
        if not table:
            return
        bits = table.valid(hand, above)
        seen = set()
        while bits:
            i = bits.bit_length() - 1
            bits ^= 1 << i
            if table.values[i] == 1729:
                continue
            for move in realizations(table.templates[i], hand):
                if move.need in seen:
                    continue
                seen.add(move.need)
                yield move
                if len(seen) >= limit:
                    return

    @lru_cache(100000)
    def final(self, hand):
        for table in self.tables.values():
            candidates = table.by_length[sum(hand)]
            if candidates and (bits := candidates & table.match(hand)):
                return next(iter(realizations(table.templates[bits.bit_length() - 1], hand)))
        return None

    def tail(self, hand):
        if finish := self.final(hand):
            return [finish]
        for width in (2, 1):
            for move in self.moves(hand, width, limit=80):
                if move.cut and (rest := self.tail(subtract(hand, move.need))):
                    return [move] + rest
        return None

    def bluff(self, hand):
        for move in self.moves(hand, 3, limit=500):
            if move.template.kind == 'prime' and self.tail(subtract(hand, move.need)):
                return move
        return None

    def defend(self, hand, above):
        trumps = list(self.moves(hand, 3, max(above, KKJ - 1), 500))
        for trump in trumps:
            check()
            left = subtract(hand, trump.need)
            if not sum(left):
                return 'out', [trump]
            if rest := self.tail(left):
                return 'direct', [trump] + rest
        for trump in trumps:
            check()
            left = subtract(hand, trump.need)
            for lead in self.moves(left, 3, above, 500):
                if lead.value < trump.value and (rest := self.tail(subtract(left, lead.need))):
                    return 'chain', [lead, trump] + rest
        return None

    def natural_tail(self, hand):
        line = self.tail(hand)
        return line if line and natural_sequence(hand, line) else None

    def opening_reply(self, hand, above):
        """Experiment S. Moves descend by value. A reserved trump may still be beaten."""
        moves = [m for m in self.moves(hand, 3, above, 10000)
                 if not uses_spare_natural(m, hand)]
        gap_limit = min(1, kkj_gap(hand))
        dual = auso = keep_finish = keep = bluff = None
        tails = lru_cache(None)(self.natural_tail)
        for lead in moves:
            check()
            left = subtract(hand, lead.need)
            finish = tails(left)
            if finish:
                if lead.value >= SIX_QJ:
                    return 'strong', [lead] + finish
                if bluff is None:
                    bluff = [lead] + finish
            if kkj_gap(left) <= gap_limit:
                if keep is None:
                    keep = [lead]
                if finish and keep_finish is None:
                    keep_finish = [lead] + finish

            # Prefer the strongest second move, then the strongest lead.
            for trump in moves:
                if trump.value < SIX_QJ or trump.value <= lead.value:
                    break
                if any(n > held for n, held in zip(trump.need, left)) or uses_spare_natural(trump, left):
                    continue
                if rest := tails(subtract(left, trump.need)):
                    line = [lead, trump] + rest
                    if finish and (dual is None or trump.value > dual[1].value):
                        dual = line
                    if auso is None or trump.value > auso[1].value:
                        auso = line
                    break
        if dual:
            return 'dual', dual
        if auso:
            return 'auso', auso
        if keep:
            return 'keep', keep_finish or keep
        if bluff:
            return 'reverse', bluff
        return None

    @lru_cache(16384)
    def threat(self, pool, width, value, count):
        if width > count or value in (57, 0):
            return False
        if width == 1 and pool[0]:
            return True
        for template in reversed(self.tables[width].templates):
            if template.value <= value:
                break
            if len(template.ranks) <= count and physically_possible(counts(template.ranks), pool):
                return True
        return False


@lru_cache(4)
def _catalog(knowledge):
    return Catalog(knowledge)


def catalog(cpu, room):
    return _catalog(knowledge_key(cpu, room))
