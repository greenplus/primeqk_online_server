"""A challenger that anticipates saved high cards on a small lead.

Use only known legal moves and public counts. This decision takes place
before any ordinary action is executed or any unknown number is generated.
"""
from upper_diamond.opening_master import hand_counts, subtract
from upper_diamond.public_control import initial_resources, choose_public_control
from upper_diamond.kuroshio import current, initiative, pursuit
from upper_diamond.kuroshio.moves import getbook, play
FLOOR = {3: 130000, 4: 13000000, 5: 1000000000}


def fresh_response(p, r):
    return r.completed_turns == 1 and p.id != r.first_player_id and (r.rule.key == 'std-11-n-c') and (not r.reverse_order) and (len(p.hand) == 11 + int(r.has_drawn)) and r.field


def chance(pool, b, hand, width, above):
    return sum((n for k, n in enumerate(pool) if n and b.strongest(current.augment(hand, k), width, above)))


def long_reply(p, r, b, h, width, above):
    if r.has_drawn or not r.deck or width > 12 or b.strongest(h, width, above):
        return
    resources = initial_resources(p, r)
    if not resources or not resources[2] or resources[2][0] is not None:
        return
    pool = resources[0]
    if chance(pool, b, h, width, above) >= 0.08 * sum(pool):
        return pursuit.draw(p, 'Long-draw')


def potential(b, h, w, x, resources):
    """The top of the opponent's visible range can exceed an ordinary reply."""
    threshold = max(x, FLOOR[w] - 1)
    best = b.strongest(h, w, threshold)
    if best:
        return True
    pool, _, queue, _ = resources
    if not queue or queue[0] is not None:
        return False
    return any((n and b.strongest(current.augment(h, k), w, threshold) for k, n in enumerate(pool)))


def defend(p, r):
    if not fresh_response(p, r):
        return
    w, x = (len(r.field), int(r.last_number))
    if w not in FLOOR and w < 8:
        return
    h, b = (hand_counts(p.hand), getbook(p, r))
    if w >= 8:
        return long_reply(p, r, b, h, w, x)
    if r.opponent_hand_count < w:
        return
    info = initial_resources(p, r)
    if not info:
        return
    if r.has_drawn:
        if not b.strongest(h, w, max(x, FLOOR[w] - 1)):
            return
    elif not potential(b, h, w, x, info):
        return
    if (a := choose_public_control(p, r)):
        return a
    # An immediate registered exit outranks a deterring reply.
    seq = next(b.sets(h, w, x), None)
    if seq and (len(seq) == 1 or seq[0].cut):
        return play(p, r, 'Break-win', seq)
    options = list(b.options(h, w, max(x, FLOOR[w] - 1), 75))
    if not r.has_drawn and r.deck:
        # A strong reply plus a free-field finish needs no further draw.
        if not options or not b.tail(subtract(h, options[0].need)):
            return pursuit.draw(p, 'Break-draw')
    if not options:
        return
    pool, n, queue, _ = info
    p.master_maguro_chase = p.master_maguro_waited = None
    move = options[0]
    if (tail := b.tail(subtract(h, move.need))):
        coverage = initiative.Replies(b, pool, n, queue, 104).coverage(move)
        line = initiative.Line(coverage, 'Break-ready', (move, *tail), tail, coverage)
        return initiative.launch(p, r, line)
    return pursuit.now(p, r, 'Break-high', move)
