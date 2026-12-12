"""On-demand finish lookup for the public-control proof."""
from functools import lru_cache
from itertools import combinations_with_replacement

from . import public_control as public
from .opening_master import CAPACITY, Move, counts
from .post_all_out_master import knowledge_key


def move_order(move):
    return -move.used_count, move.need[0], move.key


@lru_cache(maxsize=8)
def finish_index(knowledge):
    buckets = {}
    for group in public.templates_by_size(knowledge).values():
        for template in group:
            need = counts(template.ranks)
            buckets.setdefault(sum(need), {}).setdefault(need, []).append(template)
    return buckets


def requirements(held):
    # Some templates consume a literal X. Any other X can stand for one
    # natural rank, in the displayed cards or the expression materials.
    for substituted in range(held[0] + 1):
        for ranks in combinations_with_replacement(range(1, 14), substituted):
            need = list(held)
            need[0] -= substituted
            for rank in ranks:
                need[rank] += 1
            yield tuple(need)


class ExactFinishes:
    def __init__(self, search, index):
        self.search = search
        self.index = index
        self.cache = {}

    def get(self, held, default=None):
        if held not in self.cache:
            rows = self.index.get(sum(held), {})
            moves = []
            if rows:
                for need in requirements(held):
                    self.search.tick()
                    for template in rows.get(need, ()):
                        self.search.tick()
                        moves.extend(move for move in public.realizations(template, held)
                                     if move.need == held)
            self.cache[held] = tuple(sorted(moves, key=move_order))
        return self.cache[held] or default


class IndexedControlSearch(public.ControlSearch):
    def __init__(self, cpu, room):
        super().__init__(cpu, room)
        self.template_rows = self.templates()
        self.by_need = ExactFinishes(self, finish_index(knowledge_key(cpu, room)))

    def finish(self):
        return next((move for move in self.by_need.get(self.hand, ())
                     if public.legal(move, self.room)), None)

    def prepare(self):
        if self.moves is not None:
            return
        controls = []
        hand_size = sum(self.hand)
        gates = {}
        for template in self.template_rows:
            self.tick()
            if len(template.ranks) > hand_size:
                continue
            # The opening response bound sees only kind, displayed size and
            # value. The actual proof still sees the precise material queue.
            gate = template.kind, len(template.visible), template.value
            if gate not in gates:
                probe = Move(template, template.ranks, ())
                gates[gate] = (probe.cut or self.resources is None or
                               self.unanswerable(probe, self.resources[0], self.resources[1]))
            if gates[gate]:
                controls.extend(public.realizations(template, self.hand))

        controls.sort(key=move_order)
        exact = [[0] * (capacity + 1) for capacity in CAPACITY]
        prime_controls = {}
        accepted = []
        for move in controls:
            self.tick()
            if not move.cut and self.resources is not None and move.template.kind == 'prime':
                key = move.size, move.value
                if key not in prime_controls:
                    prime_controls[key] = self.advance(move, *self.resources) is not None
                if not prime_controls[key]:
                    continue
            bit = 1 << len(accepted)
            accepted.append(move)
            for rank, need in enumerate(move.need):
                exact[rank][need] |= bit
        for row in exact:
            for count in range(1, len(row)):
                row[count] |= row[count - 1]
        self.moves = self.controls = tuple(accepted)
        self.fit_index = exact
        self.control_mask = (1 << len(accepted)) - 1
