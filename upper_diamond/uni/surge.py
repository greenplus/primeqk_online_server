"""Short public continuations for long hands."""
from functools import lru_cache
from time import perf_counter
from upper_diamond.master_budget import check
from upper_diamond.opening_master import subtract
from upper_diamond.public_control import numerical_bound
from upper_diamond.tako import _table as tab

MODE = 8 | 2                   # bridge search, defensive ordering


def key_cards(h, reverse):
    return h[0] + h[1 if reverse else 13]


def pressure(h, rev):
    """Rank-only estimate of the danger of giving the lead away."""
    n = sum(h)
    if not n:
        return 1.
    keys = key_cards(h, rev)
    support = h[2]+h[3] if rev else sum(h[10:13])
    cuts = min(h[5], h[7])
    return min(.96, .15 + .145*min(4, keys) + .03*min(4, support)
               + .055*min(2, cuts) + .18*(n <= 10) + .1*(n <= 5))


def add(h, rank):
    return h[:rank] + (h[rank]+1,) + h[rank+1:]


def bound_risk(m, h, rev):
    """A strong unknown declaration can come from outside our own catalog."""
    if m.cut or sum(h) < m.size:
        return 0.
    if m.size == 1 and h[0]:
        return 1.
    bound = numerical_bound(h, m.size, rev)
    if bound is None or (bound >= m.value if rev else bound <= m.value):
        return 0.
    # Physical feasibility alone says little about registration.
    return .035 if m.size <= 4 else .115


def candidate_set(book, h, pool, n, q, res, w, number, rev, limit=26):
    """Keep full partitions, the peak, and independent low-cost responses."""
    z = tab.solver(book, rev)
    up, samples = tab.model(pool, n, q, 16)
    options = []
    seen = set()
    for plan, seq in z.query(h, up, samples, w, number, n, len(q), MODE, limit):
        m = seq[0]
        if m.need == h:
            return [(15000, seq, 'finish', dict(tag=1))]
        key = (m.size, m.value, m.need)
        if key in seen:
            continue
        seen.add(key)
        sc = plan.score
        # A spent pile re-enters the stock after a pass. Rechecking the
        # later trump avoids counting the present blockers forever.
        exposed = 0
        if plan.tag != 5:
            stock, locked, possible = list(q), list(res), tab.pack(pool)
            for i, part in enumerate(seq[:-1]):
                stock.extend(part.physical[part.size:])
                locked.extend(part.physical[:part.size])
                if part.cut:
                    stock.extend(locked)
                    locked = []
                    continue
                plus = possible
                if stock and stock[0] is not None:
                    plus += 1 << (4*stock[0])
                guard = next((p for p in seq[i+1:-1] if p.size == part.size
                              and (p.cut or z.power(p.value) > z.power(part.value))), None)
                ceiling = z.maxplay(plus, part.size)
                if guard and not guard.cut and ceiling >= z.power(guard.value):
                    exposed += 1
                elif not guard and ceiling > z.power(part.value):
                    exposed += 1
                possible += sum(1 << (4*k) for k in stock if k is not None)
                stock, locked = locked, []
            sc -= exposed * (1400 if plan.force else 320)
        if plan.tag in (6, 7) and plan.safe < 400:
            sc -= 1350
        if plan.tag == 4:
            sc -= 350
        if plan.tag == 9 and n < 12:
            sc -= 750
        options.append((sc, seq, tab.reason(plan),
                        dict(tag=plan.tag, safe=plan.safe, base=plan.score,
                             exposed=exposed, force=plan.force)))
    if w and (not options or max(x[0] for x in options) < 11000):
        ids = (tab.I*80)()
        count = z.lib.counters(tab.pack(h), w, z.power(int(number)), ids, len(ids))
        # A material-heavy move can change the value of taking the field.
        costs = set()
        for ix, idx in enumerate(ids[:count]):
            m = tab.natural(z.templates[idx], h)
            if (w, m.value, m.need) in seen or m.need in costs:
                continue
            costs.add(m.need)
            if m.need == h:
                return [(15000, [m], 'finish', dict(tag=1))]
            s = sum(z.maxplay(x, w) <= z.power(m.value) for x in samples)/len(samples)
            cost = key_cards(m.need, rev)
            sc = 4150 + max(0, 1450-ix*65) + 1700*s + 900*m.cut
            sc -= 650*cost + 400*m.need[0]
            if n <= 10:
                sc += 550*s
            options.append((int(sc), [m], 'challenge', dict(tag=8, safe=int(1000*s))))
            if len(costs) >= 12:
                break
    return sorted(options, key=lambda x: -x[0])


class Forecast:
    """Short responses using the acting player's knowledge and public draws."""
    def __init__(self, z, h, pool, n, q, stop):
        self.z, self.h, self.stop = z, h, stop
        self.worlds = tab.worlds_of(pool, n, q, 6)
        self.probe = lru_cache(None)(self._probe)
        self.calls = 0

    def _probe(self, own, other, width=0, above=0):
        check()
        self.calls += 1
        if self.calls > 500 or perf_counter() >= self.stop:
            raise tab.Exhausted
        if not own:
            return 1.
        p = tab.Plan.from_buffer_copy(self.z.probe_bytes(own, other, width, above))
        return tab.grade(p)

    def counter(self, left, opponent, queue, move, idx):
        z = self.z
        answer = tab.natural(z.templates[idx], opponent)
        theirs = subtract(opponent, answer.need)
        if not sum(theirs):
            return 0.
        # Combine pressure from ranks with an example of an attack we
        # ourselves could construct. A particular exit is never assumed.
        danger = .53*pressure(theirs,z.rev) + .47*self.probe(tab.pack(theirs),tab.pack(left))
        if answer.cut:
            return .46*(1-danger)
        available = queue + answer.physical[answer.size:]
        high = z.power(answer.value)
        ours, theirs_pack = tab.pack(left), tab.pack(theirs)
        value = self.probe(ours, theirs_pack, move.size, high)
        if available and value < .81:
            with_draw = ours + (1 << (4*available[0]))
            value = max(value, .97*self.probe(with_draw, theirs_pack, move.size, high))
        # The adversary may have spent a vital control to take this field.
        if value == 0:
            power = key_cards(left, z.rev) - key_cards(theirs, z.rev)
            return max(.02, min(.62, .56*(1-danger) + .065*power))
        return min(.99, .14 + .91*value - .12*danger)

    def contest(self, left, move, opponent, queue, passive):
        z = self.z
        risk = bound_risk(move, opponent, z.rev)
        ids = (tab.I*12)()
        k = z.lib.counters(tab.pack(opponent), move.size, z.power(move.value), ids, len(ids))
        if not k:
            return passive*(1.-risk)
        # Test a maximum, a cheaper answer, and a response that leaves
        # an attack. Include narrower repertoires and off-list replies.
        best = self.counter(left, opponent, queue, move, ids[0])
        pattern = tab.Plan.from_buffer_copy(z.probe_bytes(
            tab.pack(opponent),tab.pack(left),move.size,z.power(move.value)))
        if pattern.n and pattern.ids[0]!=ids[0] and pattern.score>=6500:
            other = self.counter(left,opponent,queue,move,pattern.ids[0])
            best = .8*min(best,other)+.2*best
        if k > 1 and best > .18:
            paid = tab.natural(z.templates[ids[0]], opponent).need
            for idx in ids[1:k]:
                other = tab.natural(z.templates[idx], opponent)
                if other.need == paid:
                    continue
                if (other.cut or other.need == opponent or
                        key_cards(other.need, z.rev) < key_cards(paid, z.rev)):
                    cheap = self.counter(left, opponent, queue, move, idx)
                    best = .75*min(best, cheap) + .25*best
                    break
        skip = .035 if move.size <= 4 else .11
        if k>=4:
            skip *= .4
        return (1.-skip)*best + skip*passive*(1-risk)

    def score(self, option):
        prior, seq, label, diag = option
        m = seq[0]
        left = subtract(self.h, m.need)
        material = m.physical[m.size:]
        replies = []
        free = []
        for hand, stock in self.worlds:
            queue = stock + material
            theirs = tab.unpack(hand)
            # If they pass, the lead returns. A cut returns it immediately.
            bound = hand + (1 << (4*queue[0]) if queue else 0)
            after = self.probe(tab.pack(left), bound)
            if label == 'control' and prior>=9500:
                after = max(after, .90)
            elif label in ('cover', 'triple', 'shift', 'relay', 'reserve'):
                after = max(after, .78 if prior >= 7200 else .55)
            free.append(after)
            if m.cut:
                replies.append(after)
                continue
            now = self.contest(left, m, theirs, queue, after)
            if queue:
                later = self.contest(left, m, add(theirs, queue[0]), queue[1:], after)
                now = .70*min(now, later) + .30*later
            replies.append(now)
        keep, free_score = sum(replies)/len(replies), sum(free)/len(free)
        adjusted = .42*prior + 6500*keep + 820*free_score
        if label=='control' and not m.cut and diag.get('safe',1000)<650:
            adjusted-=1950*(1-diag['safe']/1000)
        if label=='challenge' and diag.get('frontier') and diag['covered']<diag['frontier']:
            adjusted-=1000*(1-diag['covered']/diag['frontier'])
        if not m.cut and keep < .62:
            adjusted -= 240*key_cards(m.need, self.z.rev) + 180*m.need[0]
        if label == 'challenge' and not key_cards(m.need, self.z.rev):
            adjusted += 240
        return (int(adjusted), seq, label, dict(diag, prior=prior,
                expected=round(keep, 3), pass_value=round(free_score, 3)))


def draw_value(book, h, pool, n, q, res, w, number, rev, stop):
    # A simulated draw never touches the actual deck or the player's RNG.
    weights = pool if q[0] is None else tuple(int(x == q[0]) for x in range(14))
    total = 0.
    for rank, weight in enumerate(weights):
        if not weight:
            continue
        if perf_counter() >= stop:
            return None
        check()
        rest = pool
        if q[0] is None:
            rest = pool[:rank] + (weight-1,) + pool[rank+1:]
        rows = candidate_set(book, add(h, rank), rest, n, q[1:], res, w, number, rev, 5)
        score = rows[0][0] if rows else 0
        if rows and rows[0][2] == 'finish' and q[0] is not None:
            return 15000
        total += weight*min(12400, score)
    return int(total/sum(weights))
