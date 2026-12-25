"""Compare preserving a lead with the opponent's chance of going out.

All scoring here is advisory. A registered exit on the field is different
from the opponent getting the lead and then having a registered exit.
"""
from time import perf_counter
import cpu_player as cpu
from upper_diamond.master_budget import CURRENT
from upper_diamond.opening_master import hand_counts, subtract
from upper_diamond.public_control import initial_resources, choose_public_control
from upper_diamond.move_safety import special_exposed
from upper_diamond.kuroshio.moves import getbook, play
from upper_diamond.kuroshio import current, initiative as op, pursuit, reef
from . import resist


def decide(score, risk, alternative, has_draw=False, improvement=None):
    """A free turn for a ready opponent costs us the game.

    1-risk is the upper bound on winning after giving them the lead.
    If continuation is worse than that bound, compare it with our
    estimated chances on the occasions on which they fail to go out.
    """
    cap = 1.0 - risk
    if has_draw and improvement is not None and (improvement > score + 0.015):
        return 'draw'
    if score >= cap - 1e-12:
        return 'continue'
    if score >= cap * alternative:
        return 'continue'
    return 'preserve'


def use_exit_estimate(room, hint):
    """Preserve the first attack and its follow-up, even in a short stock."""
    unknown = getattr(room, 'public_unknown_deck_count', None)
    return not (getattr(room, 'maguro_paired', False) and not hint
                and unknown is not None and 0 <= unknown <= 6)


def information(p, model, m, score, label, shape, action):
    detail = dict(kind=label, width=m.size, coverage=round(model.coverage(m), 4),
                  value=round(score, 4), same_finish=round(model.out_against(m), 4),
                  shape=shape, choice=action)
    if model.estimate_exit:
        detail.update(exit=round(model.exit, 4), if_give_up=round(1.0 - model.exit, 4))
    else:
        detail['exit_mode'] = 'disabled_after_paired_misses'
    p.master_maguro_detail = detail


def wait(p, h):
    p.master_maguro_chase = p.master_maguro_waited = h
    p.master_maguro_reason = p.diamond_last_route_kind = 'Read-wait'
    return cpu.CpuAction('pass')


def draw_value(b, h, model, resources, stop, score):
    pool, n, queue, _ = resources
    if not queue:
        return None
    weights = pool if queue[0] is None else tuple((int(k == queue[0]) for k in range(14)))
    mass = sum(weights)
    total = seen = 0
    for k, count in enumerate(weights):
        if not count:
            continue
        if perf_counter() >= stop:
            return None
        extra = current.augment(h, k)
        if b.tail(extra):
            v = 1.0
        else:
            # Remove the hypothetical card before modelling their next draw.
            # Known cards in the queue are already outside the unknown pool.
            remaining = pool if queue[0] is not None else pool[:k] + (pool[k] - 1,) + pool[k + 1:]
            preview = resist.Risk(b, (remaining, n, queue[1:], ()), model.hint, 64,
                                  estimate_exit=model.estimate_exit)
            face_weight(preview, model.paid)
            pair = resist.best_pair(b, extra, preview, 'read', stop, 64)
            v = pair[0] if pair else 0.19
        total += count * v
        seen += count
        if total + mass - seen <= mass * (score + 0.015):
            return None
    return total / mass


def best_lead(b, h, model, stop):
    pair = resist.best_pair(b, h, model, 'read', stop, 120)
    best = (pair[0], pair[1][0], 'two') if pair else None
    if best and best[0] > 0.99:
        return best
    # A high first move alone is useful only if we can continue afterwards.
    for w in range(min(sum(h) - 1, 12), 0, -1):
        if perf_counter() >= stop:
            break
        for m in b.options(h, w, limit=25):
            if perf_counter() >= stop:
                break
            if special_exposed(m):
                continue
            left = subtract(h, m.need)
            if best and model.coverage(m) + 0.15 < best[0]:
                continue
            pair = resist.best_pair(b, left, model, 'read', stop, 62)
            value = 0.17 + 0.78 * pair[0] if pair else 0.12 + 0.035 * min(4, op.kx(left))
            score = resist.grade(model, m, value, 'read')
            if not best or score > best[0]:
                best = (score, m, 'three' if pair else 'press')
    return best


class SixRemainder:
    """Price all stages using public ranks. Protect against a direct exit too."""

    def __init__(self, ordinary, model):
        self.ordinary = ordinary
        self.model = model
        self.exit = model.exit

    def coverage(self, m, counter=None):
        safe = self.ordinary.coverage(m, counter)
        loss = self.out_against(m)
        if counter and m.size == 2 and (m.value < 57):
            safe = self.ordinary.coverage(m)
        if counter and counter.cut:
            safe = sum((x < op.INFINITY for x in self.ordinary.power(1))) / len(self.ordinary.worlds)
        return min(safe, 1.0 - loss) * (1.0 - 0.25 * loss)

    def out_against(self, m):
        return self.model.out_against(m)


def sequence(p, r, b, h, res, model, stop):
    """A draw to improve the entire sequence may be worth more than a safe first card."""
    pool, n, queue, _ = res
    strength = SixRemainder(op.Replies(b, pool, n, queue, 80), model)
    if not r.has_drawn and r.deck and (sum(h) <= 12):
        pair = pursuit.two(b, h, n, strength, stop)
        if pair and 0.24 <= pair[0] < 0.84 and reef.projection(b, h, pool, n, queue, pair[0], stop):
            information(p, model, pair[1][0], pair[0], 'Read-improve', 'two', 'draw')
            return resist.draw(p, h, 'Read-improve')

    def send(cpu, room, reason, m):
        # The displayed score is for the individual lead only, not the product
        # across a proposed chain whose remaining moves can still change.
        information(cpu, model, m, strength.coverage(m), reason, 'sequence', 'continue')
        return pursuit.now(cpu, room, reason, m)
    return pursuit.close(p, r, power=strength, send=send)


def lead(p, r, b, h, res, model, stop):
    if model.hint and model.n == 6:
        if (a := sequence(p, r, b, h, res, model, stop)):
            return a
    best = best_lead(b, h, model, stop)
    if not best:
        if not r.has_drawn and r.deck:
            return resist.draw(p, h, 'Read-improve')
        return
    score, m, shape = best
    forecast = None
    if not r.has_drawn and r.deck and (score < 0.985):
        forecast = draw_value(b, h, model, res, stop, score)
    # Give up a playable line only when no plan to finish was found.
    alt = 0.0 if shape != 'press' else min(0.6, 0.13 + 0.115 * op.kx(h))
    action = decide(score, model.exit, alt, not r.has_drawn, forecast)
    if action == 'draw' or (action == 'preserve' and (not r.has_drawn) and r.deck):
        information(p, model, m, score, 'Read-improve', shape, 'draw')
        return resist.draw(p, h, 'Read-improve')
    if action == 'preserve' and shape == 'press':
        # Last resort. Leave any guessing to the unchanged ordinary generator.
        return
    information(p, model, m, score, 'Read-push', shape, action)
    return pursuit.now(p, r, 'Read-push', m)


def response(p, r, b, h, res, model, stop, early, held, waited):
    w, x = (len(r.field), int(r.last_number))
    options = list(b.options(h, w, x, 140))
    if not options:
        if r.has_drawn or not r.deck:
            return
        pool, n, queue, _ = res
        if not queue:
            return
        weights = pool if queue[0] is None else tuple((int(k == queue[0]) for k in range(14)))
        outs = sum((v for k, v in enumerate(weights) if v and b.strongest(current.augment(h, k), w, x)))
        if held:
            return_chance = outs / sum(weights)
            if not outs or decide(return_chance * 0.82, model.exit, 0.25 if waited else 0.78) == 'preserve':
                return wait(p, h)
        if outs or early:
            return resist.draw(p, h, 'Read-draw')
        return
    for m in options:
        if m.need == h:
            return play(p, r, 'Read-end', (m,))
    best = None
    for m in options:
        if perf_counter() >= stop:
            break
        if special_exposed(m) and len(options) > 1:
            continue
        left = subtract(h, m.need)
        if b.tail(left):
            credit, shape = (1.0, 'ready')
        else:
            if best and model.coverage(m) + 0.15 < best[0]:
                continue
            pair = resist.best_pair(b, left, model, 'read', stop, 60)
            credit = 0.16 + 0.77 * (pair[0] if pair else 0.08)
            shape = 'two' if pair else 'press'
        v = resist.grade(model, m, credit, 'read')
        if not best or (v, shape == 'ready', m.value) > (best[0], best[2] == 'ready', best[1].value):
            best = (v, m, shape)
        if v > 0.996:
            break
    score, m, shape = best or (0.0, options[0], 'press')
    # A second pass while holding the same shape is less valuable.
    alt = (0.25 if waited else 0.78) if held else 0.0
    action = decide(score, model.exit, alt)
    # A draw can strengthen an unready reply, except when keeping a made
    # finish is better than either the reply or the chance to improve it.
    if action == 'preserve' and held and (not early):
        information(p, model, m, score, 'Read-wait', shape, action)
        return wait(p, h)
    if not r.has_drawn and r.deck and (score < 0.87 or shape != 'ready'):
        information(p, model, m, score, 'Read-draw', shape, 'draw')
        return resist.draw(p, h, 'Read-draw')
    information(p, model, m, score, 'Read-reply', shape, 'continue')
    return pursuit.now(p, r, 'Read-reply', m)


def face_weight(model, cost):
    """Use the faces visibly spent to update the rank distribution of the last six.

    Keep both the original sample distribution and unready hands possible.
    Score the current remaining hand, not the opponent's next hidden draw.
    """
    if model.n != 6 or cost < 1 or not model.estimate_exit:
        return
    factor = 0.25 if cost <= 2 else 0.15
    weighted = []
    mass = 0.0
    for h, after, wt in model.worlds:
        v = wt * factor ** (h[0] + sum(h[10:]))
        weighted.append((h, after, v))
        mass += v
    # Retain some uncertainty, particularly if the sample had no low-face hand.
    revised = []
    for (h, a, v), (_, _, base) in zip(weighted, model.worlds):
        revised.append((h, a, 0.72 * v / mass + 0.28 * base))
    model.worlds = revised
    model.cache.clear()
    model.ready = min(1.0, sum((wt for h, a, wt in revised if model.b.tail(h))))
    model.exit = min(1.0, sum((wt for h, a, wt in revised if model.b.tail(h) or model.b.tail(a))))


def compete(p, r):
    if r.reverse_order or r.rule.key != 'std-11-n-c':
        return
    first = bool(current.contact(p, r))
    opening = first and len(r.field) in (1, 2, 6)
    follow = getattr(p, 'master_maguro_read_follow', None)
    p.master_maguro_read_follow = None
    if first and (not opening):
        return
    if not opening and (r.completed_turns < 2 or not 1 <= r.opponent_hand_count <= 12):
        return
    if any((getattr(p, k, None) for k in ('master_tamago_line', 'master_public_control_active', 'post_all_out_master_active', 'gold_active_plan', 'master_maguro_saved', 'master_kappa_comeback', 'master_kappa_recovery', 'master_epsilon_recovery'))):
        return
    h, b = (hand_counts(p.hand), getbook(p, r))
    branch = getattr(p, 'master_maguro_branch', None)
    if branch:
        # Keep the registered retake or the saved free-field sequence.
        if not r.field or next(b.sets(h, len(r.field), int(r.last_number)), None):
            return
    if not r.field and (line := b.tail(h)):
        return play(p, r, 'Read-end', line)
    if not (res := initial_resources(p, r)):
        return
    if (a := choose_public_control(p, r)):
        return a
    # Carry the inference only as long as their remaining hand is unchanged.
    n = r.opponent_hand_count
    # If a play replaced cards, an unchanged card count alone is insufficient.
    retained = bool(follow and follow[0] == n and (not r.field or r.has_drawn))
    hint = 0.88 if opening or retained else 0.0
    paid = follow[1] if retained else 0
    if opening and len(r.field) == n == 6:
        visible = hand_counts(r.field)
        paid = visible[0] + sum(visible[10:])
    model = resist.Risk(b, res, hint, 96, estimate_exit=use_exit_estimate(r, hint))
    model.hint, model.paid = (hint, paid)
    face_weight(model, paid)
    if opening or retained:
        p.master_maguro_read_follow = (n, paid)
    waited = getattr(p, 'master_maguro_waited', None) == h
    p.master_maguro_branch = None
    p.master_maguro_waited = p.master_maguro_chase = None
    stop = min(CURRENT.get().search_deadline - 0.38, perf_counter() + 0.64)
    if not r.field:
        return lead(p, r, b, h, res, model, stop)
    return response(p, r, b, h, res, model, stop, opening, bool(b.tail(h)), waited)
