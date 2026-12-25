"""Kuroshio 2. A ready remainder is useful only as long as we can reclaim the field."""
import cpu_player as cpu
from upper_diamond.move_safety import natural_sequence
from upper_diamond.public_control import initial_resources
from .moves import play
from . import press
from . import pursuit


def augment(h, k):
    return h[:k] + (h[k] + 1,) + h[k + 1:]


def covers(h, seq):
    return bool(seq and sum((m.used_count for m in seq)) == sum(h) and natural_sequence(h, seq))


def keep(p, r, b, h):
    """The saved sequence can never overrule a changed hand or a new revolution."""
    seq, free = p.master_maguro_branch
    p.master_maguro_branch = None
    seq = seq if covers(h, seq) else ()
    free = free if covers(h, free) else ()
    if not seq and (not free):
        return
    if not r.field:
        if (line := b.tail(h)):
            return play(p, r, 'Free', line)
        return play(p, r, 'RelayNext', free or seq)
    w, x = (len(r.field), int(r.last_number))
    if (line := next(b.sets(h, w, x), None)):
        return play(p, r, 'Retake', line)
    if not free:
        return
    if w in (2, 3, 4, 5) and sum(h) > w:
        m = b.strongest(h, w, x)
        if m and m.value >= {2: 1213, 3: 131111, 4: 13101111, 5: 1000000000}[w]:
            return pursuit.now(p, r, 'Retake-high', m)
    # A quick counter to a nearly empty hand has little value if it is just
    # passed back. Only risk drawing into our finish with enough live replies.
    if r.deck and (not r.has_drawn) and (w >= 5) and (sum(h) in (w - 1, w)) and (r.opponent_hand_count <= 6):
        res = initial_resources(p, r)
        if res and res[2] and (res[2][0] is None):
            pool = res[0]
            outs = sum((count for k, count in enumerate(pool) if count and next(b.sets(augment(h, k), w, x), None)))
            if outs >= 0.14 * sum(pool):
                p.master_maguro_chase = h
                return pursuit.draw(p, 'Retake-draw')
    # If the opponent has to lead once more, retain the finish but re-check
    # legal retakes on that next turn.
    p.master_maguro_chase = h
    p.master_maguro_reason = p.diamond_last_route_kind = 'Wait'
    return cpu.CpuAction('pass')


def contact(p, r):
    if not r.field or r.reverse_order:
        return False
    if press.opening_reply(p, r):
        return True
    # A short cut at the start can postpone the first contested lead by a turn.
    return (r.completed_turns == 2 and p.id != r.first_player_id and (len(p.hand) == 11 + int(r.has_drawn)) or (r.completed_turns == 3 and p.id == r.first_player_id and r.opening_all_out_failed and (len(p.hand) == 24 + int(r.has_drawn)))) and r.opponent_hand_count <= 10
