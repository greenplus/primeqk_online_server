"""Play through a suspected ready remainder, using the public draw queue only."""
from bisect import bisect_left, bisect_right
from random import Random
from time import perf_counter
from upper_diamond.master_budget import check
from upper_diamond.opening_master import counts
from upper_diamond.move_safety import special_exposed
from upper_diamond.kuroshio import initiative as op, pursuit


class Risk:
    """Hypothetical opponent hands, with extra weight on a plausible ready finish.

    A previous small opening is public evidence. The sample is reweighted,
    never filtered by the actual opponent hand or the outcome of a game.
    """

    def __init__(self, b, resources, hint=0.0, samples=96, *, estimate_exit=True):
        self.b = b
        self.estimate_exit = estimate_exit
        pool, self.n, queue, _ = resources
        ranks = [k for k, c in enumerate(pool) for _ in range(c)]
        rng = Random(840256)
        self.cache = {}
        rows = []
        ready = 0
        for i in range(samples * (4 if hint else 1)):
            if i % 16 == 0:
                check()
            z = rng.sample(ranks, self.n + int(bool(queue) and queue[0] is None))
            hand = counts(z[:self.n])
            if queue and queue[0] is not None:
                z.append(queue[0])
            plus = counts(z)
            done = estimate_exit and bool(b.tail(hand))
            ready += done
            rows.append((hand, plus, done))
            if len(rows) >= samples and (not hint or ready >= 24):
                break
        n = len(rows)
        if not estimate_exit:
            # Retain the same unweighted hands for coverage and direct replies.
            # Zero removes the free-lead debit in grade/decide; it is not a forecast.
            self.worlds = [(h, d, 1.0 / n) for h, d, _ in rows]
            self.ready = None
            self.exit = 0.0
            return
        target = ready / n
        if hint and ready and (ready < n):
            target += hint * (1.0 - target)
        self.worlds = []
        risk = 0.0
        for hand, plus, done in rows:
            weight = target / ready if done else (1.0 - target) / (n - ready)
            if done or b.tail(plus):
                risk += weight
            self.worlds.append((hand, plus, weight))
        self.exit = min(1.0, risk)
        self.ready = target

    def values(self, w):
        if w in self.cache:
            return self.cache[w]
        table = self.b.tables[w]
        maxima = []
        final = []
        for i, (h, d, weight) in enumerate(self.worlds):
            if i % 32 == 0:
                check()
            bits = table.match(d)
            hi = table.values[bits.bit_length() - 1] if bits else 0
            if w == 1 and d[0]:
                hi = op.INFINITY
            endmask = bits & table.by_length[sum(d)]
            if d != h:
                endmask |= table.match(h) & table.by_length[sum(h)]
            last = table.values[endmask.bit_length() - 1] if endmask else 0
            if w == 1 and (h[0] and sum(h) == 1 or (d[0] and sum(d) == 1)):
                last = op.INFINITY
            maxima.append((hi, weight))
            final.append((last, weight))

        def cdf(rows):
            total = 0.0
            xx = []
            yy = [0.0]
            for v, p in sorted(rows):
                total += p
                xx.append(v)
                yy.append(min(1.0, total))
            return (xx, yy)
        self.cache[w] = (cdf(maxima), cdf(final))
        return self.cache[w]

    def coverage(self, move, counter=None):
        if move.cut:
            return 1.0
        (x, y), _ = self.values(move.size)
        if counter:
            return y[bisect_left(x, op.INFINITY if counter.cut else counter.value)]
        return y[bisect_right(x, move.value)]

    def out_against(self, move):
        if move.cut:
            return 0.0
        _, (x, y) = self.values(move.size)
        return max(0.0, 1.0 - y[bisect_right(x, move.value)])


def grade(power, m, tail, mode):
    loss = power.out_against(m)
    keep = power.coverage(m)
    if mode == 'avoid' and m.size == power.n:
        keep *= 0.08
        loss = max(loss, 0.85)
    contested = max(0.0, 1.0 - loss - keep)
    # Loss on this field is worth zero. A reply that has not won yet
    # leaves some opportunity to recover the lead.
    return min(1.0, keep * tail + contested * (0.06 + 0.12 * tail) * (1.0 - 0.52 * power.exit))


def best_pair(b, h, model, mode, stop, cap=84):
    best = None
    for w in range(min(sum(h) - 1, 12), 0, -1):
        if perf_counter() >= stop:
            break
        for line in b.sets(h, w, limit=cap):
            if special_exposed(line[0]):
                continue
            score = grade(model, line[0], 1.0, mode)
            if not best or score > best[0]:
                best = (score, line)
            if score > 0.999:
                return best
            break
    return best


def draw(p, h, reason):
    p.master_maguro_chase = h
    p.master_maguro_reason = p.diamond_last_route_kind = reason
    return pursuit.draw(p, reason)
