"""Master CPU Tamago. Normal-order policy over the shared kappa planner."""
import random

import cpu_player as diamond
from . import kappa_recovery as recovery
from .master_budget import check
from .opening_master import CAPACITY, bind_move, counts, hand_counts, no_plan_action, subtract
from .public_control import legal, realizations
from .tamago_moves import KKJ, catalog, kkj_gap

KJQJ = 13111211
KJJ = 131111


def _cover(book, cpu, room, hand):
    """Reserve an over-KJQJ reply, then find a lead and a finish around it."""
    trumps = [(m, subtract(hand, m.need)) for m in book.moves(hand, 4, KJQJ)]
    above = int(room.last_number)
    for trump, left in trumps:
        for lead in book.moves(left, 4, above, 240):
            if lead.value < KJQJ and (finish := book.final(subtract(left, lead.need))):
                return [lead, trump, finish]
    if not trumps:
        return None

    pool = subtract(CAPACITY, hand_counts(cpu.hand + room.field))
    pools = sorted({subtract(pool, move.need) for template in book.tables[4].templates
             if template.value == KJQJ and template.kind == 'prime'
             for move in realizations(template, pool)})
    best = best_score = None
    attempts = 0
    # Choose C before A in A -> trump -> C -> finish. Reserve at least 4+1 cards.
    for width in range(max(sum(left) for _, left in trumps) - 5, 0, -1):
        options = [(trump, move, left) for trump, left in trumps if sum(left) >= width + 5
                   for move in book.moves(left, width) if sum(left) >= move.used_count + 5]
        for trump, move, left in sorted(options, key=lambda item: -item[1].value):
            check()
            rest = subtract(left, move.need)
            for lead in book.moves(rest, 4, above, 240):
                if lead.value >= KJQJ or lead.used_count >= sum(rest):
                    continue
                attempts += 1
                if attempts > 9000:
                    return best
                finish = book.final(subtract(rest, lead.need))
                if not finish:
                    continue
                risk = any(book.threat(p, width, move.value, room.opponent_hand_count - 2)
                           for p in pools)
                score = (risk, -width, -move.value, -lead.value)
                if best_score is None or score < best_score:
                    best_score, best = score, [lead, trump, move, finish]
                if not risk:
                    return best
                break
    return best


def _lead(book, hand, opponent):
    for trump in book.moves(hand, 4, KJQJ):
        left = subtract(hand, trump.need)
        if finish := book.final(left):
            return [trump, finish]
        for width in range(sum(left) - 1, 0, -1):
            if width <= opponent + 2 and width != 2:
                continue
            for move in book.moves(left, width, limit=90):
                check()
                if move.cut or width > opponent + 2:
                    if finish := book.final(subtract(left, move.need)):
                        return [trump, move, finish]
    return None


def _large(book, cpu, room, hand):
    # Sample only the unknown ranks; never read the actual deck or opponent hand.
    opponent = room.opponent_hand_count
    unseen = subtract(CAPACITY, hand_counts(cpu.hand + room.reserve + room.public_known_deck_bottom))
    pool = [rank for rank, n in enumerate(unseen) for _ in range(n)]
    if len(pool) != opponent + room.public_unknown_deck_count:
        return None
    worlds = []
    for seed in range(8117, 8117 + 24):
        sample = pool.copy()
        random.Random(seed).shuffle(sample)
        if len(sample) == opponent and room.public_known_deck_bottom:
            sample.append(room.public_known_deck_bottom[0]['rank'] or 0)
        worlds.append(counts(sample[:opponent + 1]))
    best = best_score = None
    for width in range(sum(hand) - 1, 15, -1):
        for move in book.moves(hand, width):
            check()
            finish = book.final(subtract(hand, move.need))
            if not finish:
                continue
            danger = sum(bool(book.tables[width].valid(world, move.value)) for world in worlds)
            score = (danger, -width, -move.value)
            if danger <= 12 and (best_score is None or score < best_score):
                best_score, best = score, [move, finish]
            if not danger:
                return best
    return best


def _emit(cpu, room, name, line, stage=1):
    check()
    candidate = bind_move(line[0], cpu.hand)
    if not candidate:
        return None
    cpu.master_tamago_line = (name, line[1:], stage + 1) if len(line) > 1 else None
    action = recovery.commit(cpu, room, 'h', name, diamond.candidate_to_action(candidate),
                             candidate=candidate)
    cpu.diamond_last_route_kind = f'H-{name}-{stage}'
    return action


def before_recovery(cpu, room):
    if not room.has_drawn or room.reverse_order:
        return None
    opponent = room.opponent_hand_count
    if (getattr(room, "completed_turns", -1) == 2 and cpu.id == room.first_player_id and len(room.field) == 4
            and int(room.last_number) < KJQJ and len(cpu.hand) == 25 and 7 <= opponent <= 8):
        book, hand = catalog(cpu, room), hand_counts(cpu.hand)
        if book.tables[4].valid(hand, KJQJ):
            if line := _cover(book, cpu, room, hand):
                return _emit(cpu, room, 'cover', line)
            if line := _lead(book, hand, opponent):
                return _emit(cpu, room, 'lead', line)
    elif not room.field and 23 <= len(cpu.hand) <= 25 and opponent == 24:
        if line := _large(catalog(cpu, room), cpu, room, hand_counts(cpu.hand)):
            return _emit(cpu, room, 'large', line)
    if cpu.cpu_key == diamond.MASTER_MAGURO_CPU_KEY and getattr(cpu, 'master_maguro_mode', None) == 'post':
        from .maguro_opening import after_miss
        return after_miss(cpu, room)
    return None


def _play(cpu, room, move, label):
    check()
    candidate = bind_move(move, cpu.hand)
    action = recovery.commit(cpu, room, 'bluff3', label, diamond.candidate_to_action(candidate),
                             candidate=candidate)
    cpu.diamond_last_route_kind = 'J-' + label
    return action


def _opening_fallback(cpu, room):
    if cpu.cpu_key == diamond.MASTER_MAGURO_CPU_KEY and getattr(cpu, 'master_maguro_mode', None) == 'Z2':
        from .maguro_opening import offer
        if action := offer(cpu, room):
            return action
    return no_plan_action(cpu, room)


def after_draw(cpu, room):
    if (getattr(room, "completed_turns", -1) == 0 and room.has_drawn and not room.field and not room.reverse_order
            and cpu.id == room.first_player_id and len(cpu.hand) == 12 and room.opponent_hand_count == 11):
        hand = hand_counts(cpu.hand)
        if not hand[13] and (move := catalog(cpu, room).bluff(hand)):
            cpu.master_tamago_bluff = 'open'
            return _play(cpu, room, move, 'bluff')
    return _opening_fallback(cpu, room)


def _follow_bluff(cpu, room, state):
    cpu.master_tamago_bluff = None
    book, hand = catalog(cpu, room), hand_counts(cpu.hand)
    if not room.field:
        if line := book.tail(hand):
            if len(line) > 1:
                cpu.master_tamago_bluff = 'cut'
            return _play(cpu, room, line[0], 'finish')
        return None
    if len(room.field) != 3 or state == 'held':
        return None
    above = int(room.last_number)
    if state == 'open' and not room.has_drawn:
        for move in book.moves(hand, 3, above, 500):
            check()
            if move.need == hand or book.tail(subtract(hand, move.need)):
                cpu.master_tamago_bluff = 'counter'
                return _play(cpu, room, move, 'counter')
        if getattr(room, "completed_turns", -1) == 2 and above >= KJJ and book.tail(hand):
            cpu.master_tamago_bluff = 'held'
            cpu.diamond_last_route_kind = 'O-hold'
            return diamond.CpuAction('pass')
    if room.deck and not room.has_drawn:
        cpu.master_tamago_bluff = 'drawn'
        cpu.diamond_last_route_kind = 'J-draw'
        return diamond.CpuAction('draw')
    for move in book.moves(hand, 3, above, 500):
        if move.need == hand:
            return _play(cpu, room, move, 'finish')
    payload = diamond.build_composite_practice_all_out_payload(cpu, room, rng=cpu.rng, require_invalid=True)
    if payload:
        return recovery.commit(cpu, room, 'bluff3', 'recover', diamond.CpuAction('play_composite', payload))
    return None


def _follow_reply(cpu, room, state):
    """Use the free-field finish or try KKJ before resuming the stored line."""
    book, hand = catalog(cpu, room), hand_counts(cpu.hand)
    if not room.field:
        if line := book.natural_tail(hand):
            return _emit(cpu, room, 'S-take', line)
    elif len(room.field) == 3:
        above = int(room.last_number)
        if plan := book.defend(hand, above):
            return _emit(cpu, room, 'S-ready', plan[1])
        if (state == 'follow' and not room.has_drawn and room.deck and above < KKJ
                and not getattr(cpu, 'master_tamago_line', None) and kkj_gap(hand) == 1):
            cpu.master_tamago_reply = 'draw'
            cpu.diamond_last_route_kind = 'S-draw'
            return diamond.CpuAction('draw')
    return None


def choose(cpu, room, fallback):
    from .master_combined import _choose_combined

    turn = getattr(room, "completed_turns", -1)
    reply = getattr(cpu, 'master_tamago_reply', None)
    cpu.master_tamago_reply = None
    if reply and turn == 3 and not room.reverse_order:
        if action := _follow_reply(cpu, room, reply):
            return action

    pending = getattr(cpu, 'master_tamago_line', None)
    cpu.master_tamago_line = None
    if pending:
        name, line, stage = pending
        if legal(line[0], room):
            hand, rebound = hand_counts(cpu.hand), []
            for move in line:
                actual = next(iter(realizations(move.template, hand)), None)
                if not actual:
                    break
                hand = subtract(hand, actual.need)
                rebound.append(actual)
            if len(rebound) == len(line) and not sum(hand):
                return _emit(cpu, room, name, rebound, stage)

    if turn == 0 and room.has_drawn and getattr(cpu, 'master_tamago_full', False):
        cpu.master_tamago_full = False
        cpu.opening_master_phase = 'done'
        return _opening_fallback(cpu, room)
    if turn == 1 and len(room.field) == 3:
        book, hand, above = catalog(cpu, room), hand_counts(cpu.hand), int(room.last_number)
        if plan := book.defend(hand, above):
            return _emit(cpu, room, 'K-' + plan[0], plan[1])
        if (room.has_drawn and not room.reverse_order and getattr(room, 'last_play_kind', None) == 'prime'
                and (plan := book.opening_reply(hand, above))):
            if action := _emit(cpu, room, 'S-' + plan[0], plan[1]):
                cpu.master_tamago_reply = 'follow'
                return action
    if state := getattr(cpu, 'master_tamago_bluff', None):
        if action := _follow_bluff(cpu, room, state):
            return action
    action = _choose_combined(cpu, room, fallback)
    if turn == 0 and not room.has_drawn and action.kind == 'draw':
        trace = getattr(cpu, 'opening_master_trace', None)
        if trace and trace['best_current_plan']['type'] == 'fallback':
            hand = hand_counts(cpu.hand)
            if move := catalog(cpu, room).bluff(hand):
                if hand[13]:
                    cpu.master_tamago_full = True
                else:
                    cpu.master_tamago_bluff = 'open'
                    cpu.opening_master_phase = 'done'
                    return _play(cpu, room, move, 'early')
    return action
