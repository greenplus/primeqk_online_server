"""Maguro's short exchanges. Track spent physical K/X until the next recovery."""

import cpu_player as diamond
from . import kappa_recovery as recovery, master_tamago
from .kappa_comeback import is_kk
from .master_budget import check
from .master_combined import decision_snapshot
from .move_safety import uses_spare_natural
from .opening_master import hand_counts, subtract
from .public_control import initial_resources
from .tamago_moves import catalog, KKJ

KX = (0, 13)


def rank(card):
    return 0 if diamond.is_joker(card) else card['rank']


def tricks(book, hand):
    return [move for move in book.moves(hand, 2, limit=500)
            if not move.cut and not uses_spare_natural(move, hand)]


def reachable(queue, reserve, visible, material, remaining):
    """Can we buy back all our spent K/X after either draw-pass or pass?

    Materials return before the opponent can draw. Field cards, including our
    visible cards, remain locked until the pass. Track positions, not ranks
    alone, since an earlier K can belong to a completely different play.
    """
    front = [False] * len(queue) + [r in KX for r in material]
    tail = [False] * len(reserve) + [r in KX for r in visible]
    for draw in (0, 1):
        if draw and front and front[0]:
            return False
        if any((front[draw:] + tail)[remaining + 2:]):
            return False
    return True


def recover_move(queue, reserve, hand, move):
    return reachable(queue, reserve, move.physical[:move.size], move.physical[move.size:],
                     sum(hand) - sum(move.need))


def recover_candidate(queue, reserve, hand, candidate):
    visible = list(map(rank, candidate['cards']))
    material = list(map(rank, candidate.get('consume_cards', ())))
    return reachable(queue, reserve, visible, material, sum(hand) - len(visible) - len(material))


def best_kk(book, hand, queue, reserve):
    return next((m for m in tricks(book, hand) if is_kk(m)
                 and recover_move(queue, reserve, hand, m)), None)


def kk_action(c):
    return c and c['kind'] == 'composite' and c['ranks'] == (13, 13)


def risky_reply(book, resources, visible, material, value):
    """Can an overcall finish, steal material or recover a spent trump?"""
    pool, opponent, queue, reserve = resources
    head = tuple(queue) + tuple(material)
    front = [False] * len(queue) + [r in KX for r in material]
    for draw in range(1 + bool(head)):
        available = list(pool)
        if draw and head[0] is not None:
            available[head[0]] += 1
        for reply in book.moves(tuple(available), len(visible), above=value, limit=120):
            check()
            if reply.cut or reply.value <= value or sum(reply.need) > opponent + draw:
                continue
            remaining = opponent + draw - len(reply.physical)
            if not remaining or (draw and front[0]):
                return True
            # The reply's materials precede the locked cards. Check either
            # length of the queue when the opponent next gets the lead.
            released = len(reply.physical) - reply.size + len(reserve)
            cards = (front[draw:] + [False] * released + [r in KX for r in visible]
                     + [False] * reply.size)
            if any(cards[:remaining + 3]):
                return True
    return False


def bait(player, room, candidate):
    """A two-card lead instead of a four-card lead, only in a fully known endgame."""
    if (room.deck or room.has_drawn or not candidate or len(candidate['cards']) != 4
            or candidate['number'] in (57, 1729)
            or not (player.diamond_last_route_kind or '').startswith('post-all-out-tier-')):
        return None
    resources = initial_resources(player, room)
    if resources is None:
        return None
    pool, opponent, queue, reserve = resources
    if queue or reserve or sum(pool) != opponent:
        return None
    check()
    book = catalog(player, room)
    hand = hand_counts(player.hand)
    # There are no hidden draws. The unseen ranks are precisely the
    # opponent's hand, so the four-card dominance check has just one case.
    ours = next(book.moves(hand, 4, limit=1), None)
    theirs = next(book.moves(pool, 4, limit=1), None)
    if not theirs or (ours and theirs.value <= ours.value):
        return None
    check()
    moves = tricks(book, hand)
    trump = next((m for m in moves if is_kk(m)), None)
    if not trump:
        return None
    for lead in moves:
        if lead.need[0] or lead.need[13] or lead.value >= trump.value or lead.template.material:
            continue
        left = subtract(hand, lead.need)
        if subtract(left, trump.need) is None:
            continue
        # Test only the first available lead. Reserve room for two opposing
        # cards, and veto the bait if the opponent can play a recoverable KK.
        locked = tuple(lead.physical) + (None, None)
        if not best_kk(book, left, (), locked):
            return None
        check()
        if best_kk(book, pool, (), tuple(lead.physical)):
            return None
        return 'two', lead
    return None


def alternative(player, room, action, candidate):
    if not room.field:
        return bait(player, room, candidate)
    if not candidate and action.kind not in ('draw', 'pass'):
        return None
    if candidate and candidate['number'] in (57, 1729):
        return None
    if (player.diamond_last_route_kind or '').endswith(
            ('next-move-finish', 'retained-certain', 'full-control')):
        return None
    width = len(room.field)
    resources = initial_resources(player, room)
    if not resources or width not in (2, 3, 4):
        return None
    _, _, queue, reserve = resources
    book = catalog(player, room)
    hand = hand_counts(player.hand)
    above = int(room.last_number)
    visible = list(map(rank, candidate['cards'])) if candidate else []
    material = list(map(rank, candidate.get('consume_cards', ()))) if candidate else []
    spends = any(x in KX for x in visible + material)
    target = any(rank(x) in KX for x in list(room.field) + list(room.last_play_materials or ()))
    if width == 2:
        if above < 1313:
            kk = best_kk(book, hand, queue, reserve)
            if kk_action(candidate):
                if recover_candidate(queue, reserve, hand, candidate):
                    return None
                return ('KK-reorder', kk) if kk else ('KK-block', None)
            if (kk and sum(hand) > sum(kk.need)
                    and any(rank(v) == 0 or rank(v) >= 10 for v in room.field)):
                return 'KK', kk
        if kk_action(candidate):
            return None
    if width == 3 and above < KKJ and (spends or target):
        reply = next((m for m in book.moves(hand, 3, above=KKJ-1, limit=100)
                      if m.value == KKJ), None)
        if (reply and sum(hand) > 3
                and not risky_reply(book, resources, reply.physical, (), KKJ)):
            if recover_move(queue, reserve, hand, reply):
                if candidate and candidate['number'] == KKJ:
                    return None
                return 'KKJ', reply
            if (queue and not room.has_drawn
                    and reachable(queue[1:], reserve, reply.physical, (), sum(hand) - 2)):
                return 'draw-KKJ', None
    if not spends:
        return None
    if (not risky_reply(book, resources, visible, material, candidate['number'])
            and recover_candidate(queue, reserve, hand, candidate)):
        return None
    neutral = next((m for m in book.moves(hand, width, above=above, limit=500)
                    if m.value > above and not m.cut and not m.need[0] and not m.need[13]), None)
    if neutral:
        return 'keep', neutral
    if (room.last_play_kind == 'composite' and any(x in KX for x in queue[:sum(hand)+2])
            and sum(hand) >= width + 4):
        return 'out', None
    return 'pass', None


def restore(player, snapshot):
    saved, state = snapshot
    player.__dict__.clear()
    player.__dict__.update(saved)
    if state is not None:
        player.rng.setstate(state)


def choose(player, room, fallback, ordinary):
    from .maguro_recovery import intentional

    pending = getattr(player, 'master_maguro_out', None)
    player.master_maguro_out = None
    snapshot = decision_snapshot(player)
    action = ordinary(player, room, fallback)
    route = player.diamond_last_route_kind or ''
    if (player.diamond_last_certainty == 'certain'
            or route.startswith(('master-public-control', 'post-all-out-master-', 'H-'))):
        return action
    candidate = diamond.diamond_candidate_from_action(action)
    if candidate and len(diamond.candidate_consumed_cards(candidate)) >= len(player.hand):
        return action
    if room.has_drawn and pending == room.completed_turns:
        pick = 'out', None
    elif action.kind == 'play_composite' and intentional(player, candidate):
        return action
    else:
        pick = alternative(player, room, action, candidate)
    if not pick:
        return action
    label, move = pick
    restore(player, snapshot)
    player.post_all_out_master_active = None
    if move:
        return master_tamago._emit(player, room, 'AR-' + label, [move])
    if label in ('out', 'draw-KKJ'):
        if room.deck and not room.has_drawn:
            if label == 'out':
                player.master_maguro_out = room.completed_turns
            return recovery.commit(player, room, 'AR', 'draw', diamond.CpuAction('draw'))
        attempt = recovery.all_out(player, room, 'AR', inside_selector=False)
        if attempt is not None:
            return attempt
    player.diamond_last_route_kind = 'AR-' + label
    player.diamond_last_certainty = 'unclassified'
    return diamond.CpuAction('pass')


def guard_kk(player, room, dispatch):
    """Apply the same check to a real KK spelling emitted by timeout fallback."""
    from .maguro_recovery import intentional

    snapshot = decision_snapshot(player)
    action = dispatch()
    candidate = diamond.diamond_candidate_from_action(action)
    if (not kk_action(candidate) or intentional(player, candidate)
            or len(diamond.candidate_consumed_cards(candidate)) == len(player.hand)
            or player.diamond_last_certainty == 'certain'
            or (player.diamond_last_route_kind or '').startswith(
                ('master-public-control', 'post-all-out-master-'))):
        return action
    resources = initial_resources(player, room)
    if not resources or recover_candidate(resources[2], resources[3], hand_counts(player.hand), candidate):
        return action
    timeout, budget = player.last_decision_timed_out, player.master_budget_trace
    restore(player, snapshot)
    player.last_decision_timed_out = timeout
    player.master_budget_trace = budget
    player.diamond_last_route_kind = 'AR-final-KK-block'
    player.diamond_last_certainty = 'unclassified'
    return diamond.CpuAction('pass')
