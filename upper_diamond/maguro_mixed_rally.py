"""Maguro 5/6-card rallies. Compare replies against the same eight public-pool samples."""
from functools import lru_cache
from random import Random
from time import perf_counter
from statistics import median_low
from .opening_master import CAPACITY, Move, subtract, hand_counts, counts
from .move_safety import uses_spare_natural
from .public_control import initial_resources, numerical_bound
from .tamago_moves import catalog
from .master_budget import CURRENT


class OutOfTime(Exception):
    pass


def add(h, cards):
    a = list(h)
    for r in cards:
        a[r] += 1
    return tuple(a)


def cost(m):
    return m.need[0] + m.need[13]


def samples(pool, n, queue, size, seed):
    unseen = [r for r, count in enumerate(pool) for _ in range(count)]
    assert len(unseen) == n + queue.count(None)
    rng = Random(seed)
    for _ in range(size):
        rng.shuffle(unseen)
        it = iter(unseen[n:])
        yield counts(unseen[:n]), tuple(next(it) if c is None else c for c in queue)


def exposed(move, hand_size, deck_size, locked_size):
    # After our last reply the opponent can pass without drawing. If we then
    # draw and fail with all cards, how many K/X remain in the public queue?
    reach = hand_size-move.size+2
    return [sum(r in (0, 13) for r in move.physical[max(0, reach-deck_size+d-locked_size):])
            for d in range(1+bool(deck_size))]


TRUMPS = {5: 1313121311, 6: 131313121211}


def gain_loss(rows, baseline):
    # Compare initiative and worst-case values against the baseline in each
    # sampled world. Limit the number of forced losses under either metric.
    gain = [sum((a[k] > b[k]) - (a[k] < b[k]) for a, b in zip(rows, baseline))
            for k in (0, 1)]
    losses = [sum(a[k] == -2 for a in rows) for k in (0, 1)]
    return gain, losses


class Search:
    def __init__(self, player, room, n=8, seed=471, ms=3200, depth=5):
        self.start = perf_counter()
        budget = CURRENT.get()
        self.end = min(self.start + ms/1000, budget.search_deadline-.08 if budget else float('inf'))
        self.book = catalog(player, room)
        self.width = len(room.field)
        self.floor = int(room.last_number)
        self.hand = hand_counts(player.hand)
        pool, other, queue, self.locked = initial_resources(player, room)
        self.unknown = queue.count(None)
        self.worlds = list(samples(pool, other, queue, n, seed))
        self.depth = depth
        self.replies = lru_cache(None)(self._replies)
        self.tail = lru_cache(None)(self._tail)
        self.split = lru_cache(None)(self._split)
        self.control = lru_cache(None)(self.control)
        self.answers = lru_cache(None)(self.answers)
        self.line = lru_cache(None)(self._line)
        self.quality = lru_cache(None)(self.quality)

    def tick(self):
        if perf_counter() >= self.end:
            raise OutOfTime

    def _tail(self, h):
        # A known full-hand finish, optionally preceded by 57 / single X.
        size = sum(h)
        if not size:
            return False
        for table in self.book.tables.values():
            if table.by_length[size] and table.by_length[size] & table.match(h):
                return True
        if h[0] and self.tail((h[0]-1,)+h[1:]):
            return True
        if size > 2:
            rem = list(h)
            for r in (5, 7):
                i = r if rem[r] else 0
                if not rem[i]:
                    return False
                rem[i] -= 1
            return self.tail(tuple(rem))
        return False

    def _replies(self, h):
        self.tick()
        table = self.book.tables[self.width]
        bits = table.valid(h, self.floor)
        found = {}
        while bits:
            i = bits.bit_length()-1
            bits ^= 1 << i
            t = table.templates[i]
            if t.material or t.kind != 'prime':
                continue
            used = [0]*14
            ranks = []
            for r in t.visible:
                k = r if used[r] < h[r] else 0
                used[k] += 1
                ranks.append(k)
            need = tuple(used)
            if need not in found:
                found[need] = Move(t, tuple(ranks), need)
        return tuple(found.values())

    def _split(self, h):
        # Short list of real partitions for an empty field, including material.
        self.tick()
        if self.tail(h):
            return (True, True)
        for width in (9, 7, 6, 5, 4, 3, 2, 8, 12, 13):
            if width >= sum(h):
                continue
            for m in self.book.moves(h, width, limit=3):
                if not uses_spare_natural(m, h) and self.tail(subtract(h, m.need)):
                    return (False, True)
        return (False, False)

    def _line(self, h):
        # T and M consume disjoint cards. Never infer a third hand from M alone.
        ways = self.replies(h)
        for t in ways[:3]:
            rest = subtract(h, t.need)
            if self.tail(rest):
                return (None, t)
            for m in self.replies(rest)[:24]:
                if m.value < t.value and self.tail(subtract(rest, m.need)):
                    return (m, t)
        return (None, None)

    def candidates(self):
        h = self.hand
        ways = self.replies(h)
        if not ways:
            return {}
        top = ways[0]
        moves = {'max': top}
        def take(name, seq):
            m = next(iter(seq), None)
            if m and m not in moves.values():
                moves[name] = m
        take('reserve', (m for m in ways if not cost(m) and subtract(subtract(h, m.need), top.need) is not None))
        take('save_KX', (m for m in ways if not cost(m)))
        mids = [m.value for opp, _ in self.worlds for m, t in [self.line(opp)] if m]
        boundary = median_low(mids) if mids else next((m.value for m in ways if not cost(m)), top.value)
        take('edge', reversed([m for m in ways if m.value >= boundary]))
        take('below', (m for m in ways if m.value < boundary))
        # Vary the face-card budget, then retain a useful other-width partition.
        tested = list(moves.values())
        for extra in (1, 2, 3, 4):
            m = next((m for m in ways if not cost(m) and len(str(m.value)) <= self.width+extra), None)
            if m and m not in tested:
                tested.append(m)
        def rank(m):
            left = subtract(h, m.need)
            return (*self.split(left), subtract(left, top.need) is not None,
                    min(left[5], left[7]), -cost(m), m.value)
        take('shape', sorted(tested, key=rank, reverse=True))
        take('alternative', sorted([m for m in tested if m not in moves.values()], key=rank, reverse=True))
        return moves

    def secure(self, h, move, locked, known):
        # Bound from the acting player's public knowledge only, assuming a draw.
        # Unknown slots precede known bottom. Exclude only known cards still locked.
        pool = subtract(CAPACITY, add(h, locked+known))
        if pool is None:
            return False
        bound = numerical_bound(pool, self.width)
        return bound is not None and move.value >= bound

    def control(self, h, move, locked, q, u):
        left = subtract(h, move.need)
        if not sum(left):
            return 2
        if not self.secure(h, move, locked, q[max(1, u):]):
            return 0
        return 2 if self.tail(left) else 1

    def answers(self, h, above, locked, q, u):
        # Opponent sees only its own hand and public cards. Include a lower control.
        ways = [m for m in self.replies(h) if m.value > above]
        if not ways:
            return []
        mid, trump = self.line(h)
        group = [m for m in (mid, trump, ways[0], next((x for x in ways if not cost(x)), None), ways[-1])
               if m and m.value > above]
        for m in ways[:16]:
            if self.control(h, m, locked, q, u) == 2:
                group.insert(0, m)
                break
        return list(dict.fromkeys(group))

    def after_play(self, h, other, m, locked, q, u, ply):
        self.tick()
        rest = subtract(h, m.need)
        power = self.control(h, m, locked, q, u)
        if power == 2:
            return 2
        pile = locked+m.physical
        if power or ply >= self.depth:
            if not power:
                return 0
            return self.initiative(rest, add(other, q[:1]), q[1:]+pile, max(u-1, 0))
        # Prefer a ready control to a draw. Otherwise re-evaluate after one draw.
        if q and not any(self.control(other, x, pile, q, u) == 2 for x in self.answers(other, m.value, pile, q, u)):
            other = add(other, q[:1])
            q = q[1:]
            u = max(u-1, 0)
        replies = self.answers(other, m.value, pile, q, u)
        if not replies:
            return self.initiative(rest, other, q+pile, u)
        return -self.after_play(other, rest, replies[0], pile, q, u, ply+1)

    def evaluate(self, move, opp, q):
        h = self.hand
        u = self.unknown
        if isinstance(move, int):
            # pass (0) or known failed composite consuming this many cards.
            h = add(h, q[:move])
            return (-self.initiative(opp, h, q[move:]+self.locked, max(0, u-move)),)*2+(0,)
        left = subtract(h, move.need)
        pile = self.locked+move.physical
        if self.control(h, move, self.locked, q, u) == 2:
            return (2, 2, 1)
        out = []
        for draw in range(1+bool(q)):
            b = add(opp, q[:draw])
            deck = q[draw:]
            unk = max(0, u-draw)
            opts = self.answers(b, move.value, pile, deck, unk)
            for m in opts:
                score = -self.after_play(b, left, m, pile, deck, unk, 2)
                power = self.control(b, m, pile, deck, unk)
                # Natural order: finish, safe tail, planned M, control, economical reply.
                mid, _ = self.line(b)
                out.append(((power == 2, m == mid, power, -cost(m), m.value, -draw), score))
            # Draw-pass and no-draw pass; allow a representative failed composite.
            out.append(((False, False, 0, -10, 0, draw), self.initiative(left, b, deck+pile, unk)))
            if deck and sum(b) >= self.width+4 and (numerical_bound(b, self.width) or 0) > move.value:
                k = min(sum(b), max(self.width+4, len(deck)))
                recovered = add(b, deck[:k])
                out.append(((False, False, 0, -8, 0, draw), self.initiative(left, recovered, deck[k:]+pile, max(0, unk-k))))
        high = self.replies(h)[0]
        return max(out, key=lambda x:x[0])[1], min(v for _, v in out), int(subtract(left, high.need) is not None)

    def quality(self, h):
        # Retain K/X, a second digit per face, J as a terminator and a cut.
        return (h[0]+h[13], int(h[11] > 0), sum(h[10:]), min(h[5], h[7], 1))

    def initiative(self, h, other, q, u):
        if self.tail(h):
            return 2
        if self.split(h)[1]:
            return 1
        if self.tail(other):
            return -1
        if q:
            # Simulated draw and failed all-out. Include ALL the other cards
            # drawn, and the positional cost of giving the opponent the lead.
            reach = sum(h)+2
            after = add(h, q[:reach])
            if not self.split(other)[1] and self.split(after)[1]:
                return 1
        return 0

    def ranked(self, baseline, kama_size):
        opts = {'current': baseline}
        if baseline != 0:
            opts['pass'] = 0
        if kama_size and kama_size != baseline:
            opts['kama'] = kama_size
        opts.update({k: m for k, m in self.candidates().items() if m != baseline})
        high = self.replies(self.hand)
        mids = [m.value for h, _ in self.worlds for m, t in [self.line(h)] if m]
        diag = {}
        for k, m in list(opts.items()):
            if isinstance(m, int):
                continue
            left = subtract(self.hand, m.need)
            risk = exposed(m, sum(self.hand), len(self.worlds[0][1]), len(self.locked))
            ready = self.split(left)
            if k != 'current' and min(risk) >= 2 and not ready[0]:
                del opts[k]
                continue
            diag[k] = dict(value=m.value, retained=self.quality(left), split=ready[1],
                         stops=sum(m.value >= v for v in mids), risk=risk,
                         reserve=bool(high and subtract(left, high[0].need) is not None))
        scores = [[] for _ in opts]
        for h, q in self.worlds:
            for row, m in zip(scores, opts.values()):
                row.append(self.evaluate(m, h, q))
        ranks = [gain_loss(row, scores[0]) for row in scores]
        eligible = []
        for i, (k, (gain, loss)) in enumerate(zip(opts, ranks)):
            d = diag.setdefault(k, dict(size=opts[k] if isinstance(opts[k], int) else None))
            d.update(gain=gain, loss=loss)
            if gain[0] > 0 and gain[1] >= 0 and all(a <= b for a, b in zip(loss, ranks[0][1])):
                # Within one sample of the leader, prefer a concrete next
                # attack, then a reusable trump, then preserved hand quality.
                eligible.append(k)
        pick = 'current'
        if eligible:
            top = max(diag[k]['gain'][0] for k in eligible)
            def key(k):
                d = diag[k]
                return (d['gain'][1], d.get('split', False), d.get('reserve', False),
                        d['gain'][0], d.get('retained', (-1,)), d.get('stops', 0), d.get('value', 0))
            pick = max((k for k in eligible if diag[k]['gain'][0] >= top-1), key=key)
        if len(self.locked) == self.width and pick == 'max' and 'reserve' in diag:
            if not diag['max']['split'] and mids and diag['reserve']['stops'] == len(mids):
                pick = 'reserve'
        return opts[pick], diag, pick, len(mids)

    def shape(self, h):
        if self.tail(h):
            return ['tail']
        for w in (9, 7, 6, 5, 4, 3, 8, 12, 13):
            if w >= sum(h):
                continue
            self.tick()
            for m in self.book.moves(h, w, limit=4):
                if uses_spare_natural(m, h):
                    continue
                left = subtract(h, m.need)
                if self.tail(left):
                    return [m.value, 'tail']
                if w not in (5, 6, 7, 9) or sum(left) <= w:
                    continue
                for a in self.book.moves(left, w, limit=10):
                    if a.value < m.value and not uses_spare_natural(a, left) and self.tail(subtract(left, a.need)):
                        return [a.value, m.value, 'tail']
        return []

    def compare(self, baseline, kama_size):
        move, options, pick, middle = self.ranked(baseline, kama_size)
        counter = len(self.locked) == 2 * self.width
        if self.locked and self.unknown:
            previous = options[pick]
            alternatives = []
            for label, candidate in self.candidates().items():
                if label not in options:
                    continue
                d = options[label]
                d['now'] = self.shape(subtract(self.hand, candidate.need))
                if cost(candidate) or not d['now'] or any(d['loss']):
                    continue
                if not counter:
                    if not d['reserve'] or d['stops'] < middle or not middle:
                        continue
                    if d['gain'][0] < 0 or d['gain'][1] < -2:
                        continue
                elif d['gain'][0] < -2 or d['gain'][1] < -3:
                    continue
                grade = (d['reserve'], *d['gain'], d['retained'], candidate.value)
                alternatives.append((grade, label, candidate))
            keep = previous.get('now') and (not counter or previous['retained'][0] == self.quality(self.hand)[0])
            if alternatives and not keep and (counter or not previous.get('reserve')):
                _, pick, move = max(alternatives)

        # Do not replace the lead player's recovery just to stay in a rally.
        # Require a concrete tail, reserve trump or very long control.
        if counter and isinstance(baseline, int) and baseline > 0 and not isinstance(move, int):
            selected = options[pick]
            shape = selected.get('now') or []
            if shape == ['tail'] or (shape and selected['reserve']):
                return move
            if len(shape) >= 2 and shape[-1] == 'tail':
                if shape[-2] in TRUMPS.values() or shape[-2] >= 10**12:
                    return move
            return baseline
        return move
