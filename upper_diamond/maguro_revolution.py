"""Maguro's public-information revolution choices. All new plans are heuristic."""
from dataclasses import dataclass

from . import master_epsilon as ep
from .master_budget import check
from .move_safety import uses_spare_natural, special_exposed
from .opening_master import Move, ZERO, physically_possible, subtract
from .public_control import initial_resources, numerical_bound


def clean_lead(move, opponent, draw):
    # Don't expose 57/1729 or an ordinary reply that empties the other hand.
    return (move.size > 1 and not move.cut and not ep.revolution_move(move)
            and not special_exposed(move, True) and move.size != opponent
            and not ((draw or move.template.material) and move.size == opponent + 1))


def alternative(search, moves, old):
    """Only replace a single-card lead. Prefer a finish if the opponent passes."""
    if search.room.field or not old or old.size != 1:
        return old
    best, chosen = None, old
    for move in moves:
        check(search.cpu)
        if not ep.preserves_revolution_cards(move, search.held):
            continue
        if not clean_lead(move, search.state.opponent, search.state.queue):
            continue
        left = subtract(search.held, move.need)
        key = (not search.finish(left), -move.used_count, -move.size, move.value, move.key)
        if best is None or key < best:
            best, chosen = key, move
    return chosen


def reclaim(search):
    """Recover the real ace of an unanswered A729 if it is still reachable."""
    room = search.room
    ctx = getattr(room, 'revolution_recovery_context', None)
    if (room.field or not ctx or ctx['active'] or ctx['closing_player'] != search.cpu.id
            or ctx['closing_ids'] != ctx['trigger_ids'] or search.state.reserve):
        return False
    queue = search.state.queue
    if not queue or len(queue) > sum(search.held) + (0 if room.has_drawn else 2):
        return False
    ids = {str(c['card_id']) for c in room.public_known_deck_bottom if ep.rank(c) == 1}
    return sum(search.held[:2]) == 3 and bool(ids.intersection(ctx['trigger_ids']))


@dataclass(frozen=True)
class Attack:
    first: Move
    trump: Move
    last: Move
    kind: str


def requirement(trump, pool, tie=False):
    """Rank a numeric bound ahead of one requiring at least three A/X to beat.

    While planning, count a tie as a threat. We need to overtake the reply.
    """
    if trump.cut:
        return 0
    value = trump.value + int(tie)
    if not ep.bound_beats(numerical_bound(pool, trump.size, True), value, True):
        return 0
    if trump.template.visible[:3] != (1, 0, 1):
        return None
    return 1 if all(x + a >= 3 for x, a in ep.reply_costs(pool, trump.size, value)) else None


def trumps(search):
    for move in search.moves:
        if not 3 <= move.size <= 9 or move.template.material or ep.revolution_move(move):
            continue
        if move.template.visible[0] != 1 or special_exposed(move, True):
            continue
        if move.need[0] + move.need[1]:
            yield move


def lines(search, legal_moves, allow_decoy):
    """Find a lead without A/X, a small trump and an exact registered finish."""
    state = search.state
    leads = {}
    for move in legal_moves:
        check(search.cpu)
        if move.need[0] + move.need[1] or not clean_lead(move, state.opponent, state.queue):
            continue
        if move.used_count + 4 > sum(search.held):
            continue
        key = move.need, move.size
        if key not in leads or move.value < leads[key].value:
            leads[key] = move
    if not leads:
        return None

    # Because no A/X leaves with the lead, this bound also covers draws of
    # materials released by that lead and of any returned display cards.
    pool = ep.flow(state).pool[:2] + ep.CAPACITY[2:]
    replies = []
    for trump in trumps(search):
        check(search.cpu)
        risk = requirement(trump, pool, True)
        if risk is not None:
            replies.append((risk, trump))
    replies.sort(key=lambda pair: (pair[0], pair[1].value, pair[1].key))
    by_size = {}
    for lead in leads.values():
        by_size.setdefault(lead.size, []).append(lead)
    best = None
    for decoy in ((False, True) if allow_decoy else (False,)):
        for risk, trump in replies:
            check(search.cpu)
            reserve = subtract(search.held, trump.need)
            options = leads.values() if decoy else by_size.get(trump.size, ())
            for lead in options:
                check(search.cpu)
                if decoy == (lead.size == trump.size) or (not decoy and lead.value <= trump.value):
                    continue
                tail = subtract(reserve, lead.need)
                if not tail or tail == ZERO or tail not in search.by_need:
                    continue
                left = subtract(search.held, lead.need)
                if uses_spare_natural(trump, left):
                    continue
                last = search.finish(tail)
                if not last:
                    continue
                key = risk, -lead.size, lead.value, trump.value, last.key
                if best is None or key < best[0]:
                    best = key, Attack(lead, trump, last, 'decoy' if decoy else 'pair')
        if best:
            return best[1]
    return None


def four_power(search, own, pool, opponent, queue):
    """Compare registered four-card replies, counting composite materials too."""
    high = max((move.value for move in search.by_size.get(4, ())
                if not ep.revolution_move(move) and subtract(own, move.need) is not None
                and not uses_spare_natural(move, own)), default=0)
    if not high:
        return None
    other = 0
    could_finish = False
    for template in ep.catalog(*ep.knowledge_key(search.cpu, search.room)):
        if len(template.visible) != 4 or template.value <= 1729:
            continue
        check(search.cpu)
        cost = len(template.ranks)
        if cost > opponent + bool(queue):
            continue
        if physically_possible(ep.counts(template.ranks), pool):
            other = max(other, template.value)
            could_finish |= cost == opponent or bool(queue) and cost == opponent + 1
    return high, other, could_finish


def flip(search, legal_moves):
    """Restore normal order only when K/X and a four-card overcall survive."""
    held = search.held
    if held[0] + held[13] < 3:
        return None
    move = next((m for m in legal_moves if ep.revolution_move(m)), None)
    if move is None:
        return None
    info = initial_resources(search.cpu, search.room)
    if not info:
        return None
    pool, opponent, queue, _ = info
    if queue and queue[0] is not None:
        pool = tuple(n + int(rank == queue[0]) for rank, n in enumerate(pool))
    left = subtract(held, move.need)
    if left[0] + left[13] <= pool[0] + pool[13]:
        return None
    power = four_power(search, left, pool, opponent, queue)
    if power and power[0] > power[1] and not power[2]:
        return move
    return None


class MaguroSearch(ep.Search):
    """Keep alternatives local to the current player's search and time budget."""

    def protected_reply(self, moves):
        old = super().protected_reply(moves)
        if self.state is None:
            return old
        self.legal_options = moves
        # Preserve a usable fallback even if the next step reaches the deadline.
        self.cpu.master_epsilon_deadline_move = old
        backup = alternative(self, moves, old)
        if not backup or self.room.field or self.state.reserve or sum(self.held[:2]) > 2:
            return backup
        self.cpu.master_epsilon_deadline_move = backup
        return ep.bounded_search(80, flip, self, moves) or backup

    def generalized(self, held, state, depth, field=None):
        # Only at the root, after mate, public control and recovery. Keep
        # epsilon's three-play plan ahead of different-width decoys.
        if held == self.held and hasattr(self, 'legal_options'):
            if depth == 3:
                result = ep.bounded_search(220, lines, self, self.legal_options, False)
                if result:
                    return result
            if depth == 4:
                if reclaim(self):
                    return 'reclaim'
                result = ep.bounded_search(300, lines, self, self.legal_options, True)
                if result:
                    return result
        return super().generalized(held, state, depth, field)

    def launch(self, plan):
        if plan == 'reclaim':
            return ep.draw_or_all_out(self.cpu, self.room, 'rev-reclaim')
        if not isinstance(plan, Attack):
            return super().launch(plan)
        self.cpu.master_epsilon_generalized = (
            ep.knowledge_key(self.cpu, self.room), subtract(self.held, plan.first.need), plan,
        )
        return ep.play(self.cpu, plan.first, 'rev-' + plan.kind)

    def follow(self, pending):
        key, expected, plan = pending
        if not isinstance(plan, Attack):
            return super().follow(pending)
        if self.state is None or key != ep.knowledge_key(self.cpu, self.room) or self.held != expected:
            return None
        move = plan.trump
        if (not ep.legal(move, self.room) or (plan.kind == 'decoy' and self.room.field)
                or uses_spare_natural(move, self.held) or subtract(self.held, move.need) != plan.last.need
                or requirement(move, self.state.pool) is None):
            return None
        # Re-evaluate the finish on the next turn, including any overcall.
        return ep.play(self.cpu, move, 'rev-trump')
