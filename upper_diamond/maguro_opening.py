"""Maguro opening bluffs and replies, evaluated inside the Master time budget."""
from random import Random

import cpu_player as diamond

from . import master_tamago as tamago
from .master_budget import check
from .move_safety import uses_spare_natural
from .opening_master import CAPACITY, counts, hand_counts, subtract
from .public_control import initial_resources, realizations
from .tamago_moves import catalog


def _pending(cpu):
    line = getattr(cpu, 'master_tamago_line', None)
    return bool(line and line[0] in ('Z4', 'Z5') and line[2] == 2)


def mode(cpu, room):
    turn = getattr(room, 'completed_turns', -1)
    if turn == 0:
        return 'Z2'
    if turn == 2 and _pending(cpu):
        return 'Hold' if room.field and not room.reverse_order else 'Zfollow'
    if not room.reverse_order:
        if (turn == 2 and room.opening_all_out_failed and len(room.field) in (4, 5, 6)
                and cpu.id == room.first_player_id):
            return 'post'
        if turn == 1 and len(room.field) in (4, 5) and cpu.id != room.first_player_id:
            return 'early'
    return 'T'


def _play(cpu, room, label, line):
    cpu.opening_master_phase = cpu.second_opening_master_phase = 'done'
    cpu.master_tamago_full = False
    cpu.master_tamago_bluff = cpu.master_tamago_reply = None
    return tamago._emit(cpu, room, label, line)


def _leads(book, hand, width, above=None):
    for move in book.moves(hand, width, above, limit=1500):
        check()
        if not uses_spare_natural(move, hand):
            yield move


def _counter(book, hand, width, above):
    for move in _leads(book, hand, width, above):
        if move.need == hand:
            return [move]
        if tail := book.natural_tail(subtract(hand, move.need)):
            return [move, *tail]


def _max_value(table, hand):
    bits = table.match(hand)
    return table.values[bits.bit_length() - 1] if bits else 0


def _preferred_line(book, hand):
    # Compare both widths against the same hypothetical hands. Neither the
    # unknown deck nor the game RNG enters the sample.
    pool = [r for r, n in enumerate(subtract(CAPACITY, hand)) for _ in range(n)]
    rng = Random(7310141)
    worlds = [counts(rng.sample(pool, 12)) for _ in range(48)]
    best = line = None
    for width in (4, 5):
        maxima = []
        for world in worlds:
            check()
            maxima.append(_max_value(book.tables[width], world))
        for lead in _leads(book, hand, width):
            rest = subtract(hand, lead.need)
            if sum(rest) < 6 or not (tail := book.natural_tail(rest)):
                continue
            backup = _counter(book, rest, width, lead.value)
            cap = backup[0].value if backup else 0
            unreturned = sum(v <= lead.value for v in maxima)
            covered = unreturned + sum(lead.value < v < cap for v in maxima)
            rank = (covered, unreturned, bool(backup), sum(rest), -len(tail), lead.value)
            if best is None or rank > best:
                best, line = rank, [lead, *tail]
    # A five-card lead without a return-to-finish goes back to Tamago's
    # original fallback, even when a lower-ranked four-card lead exists.
    if line and (line[0].size == 4 or best[2]):
        return line


def offer(cpu, room):
    """Only intervene at Tamago's final no-plan decision after the first draw."""
    if (room.completed_turns == 0 and cpu.id == room.first_player_id and room.has_drawn
            and not room.field and not room.reverse_order and len(cpu.hand) == 12
            and room.opponent_hand_count == 11):
        hand = hand_counts(cpu.hand)
        if not hand[0] and not hand[13]:
            if line := _preferred_line(catalog(cpu, room), hand):
                return _play(cpu, room, 'Z' + str(line[0].size), line)


def _responses(book, hand, width, above):
    # For defence the natural-card check must precede deduplication by cost.
    table = book.tables[width]
    bits = table.valid(hand, above)
    seen = set()
    while bits:
        check()
        i = bits.bit_length() - 1
        bits ^= 1 << i
        template = table.templates[i]
        if template.value == 1729:
            continue
        for move in realizations(template, hand):
            if not uses_spare_natural(move, hand):
                if move.need not in seen:
                    seen.add(move.need)
                    yield move
                break


def _finish_limit(table, resources):
    """Upper bound on the opponent's known one-play finish, including a draw."""
    pool, n, queue, _ = resources
    if queue and queue[0] is not None:
        pool = tuple(x + (rank == queue[0]) for rank, x in enumerate(pool))
    bits = table.match(pool) & (table.by_length[n] | (table.by_length[n + 1] if queue else 0))
    return table.values[bits.bit_length() - 1] if bits else 0


def _maxima(table, resources):
    pool, n, queue, _ = resources
    cards = [r for r, k in enumerate(pool) for _ in range(k)]
    size = n + int(bool(queue) and queue[0] is None)
    rng = Random(5614001)
    values = []
    for _ in range(48):
        check()
        bag = rng.sample(cards, size)
        if queue and queue[0] is not None:
            bag.append(queue[0])
        values.append(_max_value(table, counts(bag)))
    return values


def _keep_maximum(book, hand, width, above, limit, urgent=False):
    """Reserve the strongest reply if a lower one also stops a known finish."""
    options = _responses(book, hand, width, above)
    first = next(options, None)
    if first is None or urgent or first.value < limit:
        return first, False
    for move in options:
        check()
        if move.value < limit:
            break
        if move.value < first.value:
            left = subtract(hand, move.need)
            saved = next(_responses(book, left, width, move.value), None)
            if saved and saved.value == first.value:
                return move, True
    return first, False


def after_miss(cpu, room):
    """Last chance to reply before K/X recovery on a missed opening all-out."""
    width = len(room.field)
    if (room.completed_turns != 2 or not room.opening_all_out_failed or room.reverse_order
            or cpu.id != room.first_player_id or len(cpu.hand) != 25 or not room.has_drawn
            or width not in (4, 5, 6)):
        return
    resources = initial_resources(cpu, room)
    if resources is None:
        return
    book = catalog(cpu, room)
    limit = _finish_limit(book.tables[width], resources)
    move, kept = _keep_maximum(book, hand_counts(cpu.hand), width, int(room.last_number),
                                limit, room.opponent_hand_count in (width - 1, width))
    if move:
        return _play(cpu, room, 'Reserve0' if kept else 'High0', [move])


def _opening_reply(cpu, room):
    width, n = len(room.field), room.opponent_hand_count
    resources = initial_resources(cpu, room)
    if resources is None:
        return
    book, hand = catalog(cpu, room), hand_counts(cpu.hand)
    above = int(room.last_number)
    table = book.tables[width]
    limit = _finish_limit(table, resources)
    first = next(_responses(book, hand, width, above), None)
    if first is not None:
        threshold = min(first.value, limit)
        best = power = None
        for move in _responses(book, hand, width, above):
            if move.need == hand:
                return _play(cpu, room, 'CloseNow', [move])
            if move.value < threshold:
                continue
            left = subtract(hand, move.need)
            line = book.natural_tail(left)
            saved = next(_responses(book, left, width, move.value), None)
            counter = bool(saved and (saved.need == left or book.natural_tail(subtract(left, saved.need))))
            if not line and not counter:
                continue
            if power is None:
                power = _maxima(table, resources)
            # Conditional coverage only. The public samples do not prove a win.
            covered = sum(bool(line) if v <= move.value else bool(counter and v < saved.value)
                          for v in power)
            rank = (covered, bool(line), counter, move.value)
            if best is None or rank > best[0]:
                best = rank, move, line, counter
        if best and (best[2] or (room.has_drawn and best[0][0] >= 24)):
            _, move, line, counter = best
            label = 'TwoWays' if line and counter else 'Ready' if line else 'Counter'
            return _play(cpu, room, label, [move, *(line or ())])
    if not room.has_drawn and room.deck:
        return diamond.CpuAction('draw')
    if first is None:
        return
    if n in (width - 1, width):
        return _play(cpu, room, 'BlockNow', [first])
    power = _maxima(table, resources)
    move, kept = _keep_maximum(book, hand, width, above, limit)
    if kept and sum(v <= move.value for v in power) >= 32:
        return _play(cpu, room, 'Spare0', [move])
    if sum(v <= first.value for v in power) >= 24:
        return _play(cpu, room, 'Press', [first])


def choose(cpu, room, fallback, ordinary, mode):
    if mode == 'early':
        if action := _opening_reply(cpu, room):
            return action
    elif mode == 'Hold' and _pending(cpu) and not room.has_drawn:
        width = len(room.field)
        if width == int(cpu.master_tamago_line[0][-1]):
            line = _counter(catalog(cpu, room), hand_counts(cpu.hand), width, int(room.last_number))
            if line:
                return _play(cpu, room, 'Zcounter', line)
        cpu.master_tamago_line = None
        cpu.diamond_last_route_kind = 'Z-hold'
        return diamond.CpuAction('pass')
    # Tamago rechecks a stored line on a free field. The Z2 and post modes
    # can only change a fallback inside the ordinary choice.
    return ordinary(cpu, room, fallback)
