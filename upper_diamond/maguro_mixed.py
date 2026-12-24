"""Maguro mixed play after two failed opening all-outs.

Each seat owns its continuation. The public room snapshot supplies whether
the first lead was a five/six-card prime and whether the reply just recovered.
"""
from bisect import bisect_left
from copy import copy
from functools import cmp_to_key, lru_cache
from math import log2, prod
from time import perf_counter

import cpu_player as diamond
from . import kappa_recovery as recovery, master_tamago, post_all_out_master as post
from . import maguro_mixed_kx as kx
from .maguro_mixed_rally import Search, OutOfTime, TRUMPS
from .master_budget import MasterDeadline
from .master_combined import decision_snapshot
from .move_safety import natural_sequence, uses_spare_natural
from .opening_master import bind_move, counts, hand_counts, subtract
from .public_control import initial_resources
from .tamago_moves import catalog


def protected(player, room):
    """Keep active continuations, including an unproved but still playable plan."""
    if getattr(player, 'master_maguro_saved', None):
        return True
    for name in ('master_tamago_line', 'master_public_control_active', 'gold_active_plan',
                 'master_kappa_comeback', 'master_kappa_recovery', 'revolution_master_active'):
        if getattr(player, name, None):
            return True
    active = getattr(player, 'post_all_out_master_active', None)
    if not active:
        return False
    if active.get('model') != 'three_step' or active.get('branch_certificate'):
        return True
    # A three-step plan can have become stale on the opponent's last play.
    probe = copy(player)
    probe.__dict__ = decision_snapshot(player)[0]
    return post.continue_plan(probe, room) is not None or bool(probe.post_all_out_master_active)


def mode(cpu, room):
    """Called on the pre-draw decision of a paired opening only."""
    width = len(room.field)
    if getattr(room, 'maguro_am_opening', False) and (
            getattr(cpu, 'master_maguro_saved', None) or
            (width in TRUMPS and (room.completed_turns in (3, 4)
             or getattr(room, 'maguro_am_recovered', False)
             or int(room.last_number) == TRUMPS[width]))):
        return 'AM'
    if (not room.reverse_order and not room.has_drawn
            and (width in (2, 3, 4) or (not width and not room.deck))
            and not protected(cpu, room)):
        return 'K'
    return ''


def guard_action(cpu, room, dispatch, mode):
    """Wrap the budgeted selector, including its normal emergency path."""
    if mode == 'K':
        return kx.guard_kk(cpu, room, dispatch)
    saved = getattr(cpu, 'master_maguro_saved', None)
    cpu.master_maguro_saved = None
    if not room.has_drawn:
        cpu.master_maguro_resume_turn = room.completed_turns if saved else None
    cpu.master_maguro_resume = saved
    resuming = getattr(cpu, 'master_maguro_resume_turn', None) == room.completed_turns
    cpu.master_maguro_rally = not resuming
    try:
        return dispatch()
    finally:
        cpu.master_maguro_resume = None
        cpu.master_maguro_rally = False


def hold_sequence(player, room):
    """Identify a previously planned trump that the opponent has just matched."""
    width = len(room.field)
    if (width not in TRUMPS or room.rule.key != 'std-11-n-c' or not room.opening_all_out_failed
            or room.reverse_order or room.has_drawn or not room.deck or room.last_play_kind != 'prime'
            or int(room.last_number) != TRUMPS[width]):
        return None
    active = getattr(player, 'post_all_out_master_active', None) or {}
    seq = tuple(active.get('sequence') or ())
    if (active.get('model') != 'three_step' or len(seq) < 2
            or active.get('knowledge') != post.knowledge_key(player, room) or seq[0].size != width):
        return None
    middle = (room.completed_turns == 4 and len(seq) >= 3 and not active.get('branch_certificate')
              and seq[0].value < TRUMPS[width] and seq[1].size == width and seq[1].value == TRUMPS[width])
    if not middle and seq[0].value != TRUMPS[width]:
        return None
    hand = hand_counts(player.hand)
    if (hand != active.get('expected') or sum(hand) != sum(sum(m.need) for m in seq)
            or not natural_sequence(hand, seq)):
        return None
    if any(m.value > TRUMPS[width] and not uses_spare_natural(m, hand)
           for m in catalog(player, room).moves(hand, width, TRUMPS[width], limit=30)):
        return None
    return middle, seq


def resume(player, room, best=None):
    """Recheck the saved line before an unrelated fallback or longer heuristic."""
    saved = getattr(player, 'master_maguro_resume', None)
    if not saved:
        return None
    pid, rule, knowledge, hand, seq = saved
    if (player.id != pid or room.field or room.has_drawn or room.reverse_order or room.rule.key != rule
            or not room.opening_all_out_failed or hand_counts(player.hand) != hand
            or post.knowledge_key(player, room) != knowledge or player.post_all_out_master_active):
        return None
    if best is not None:
        if (best.model != 'three_step' or hasattr(best, 'root') or best.response_nodes or best.pass_node
                or sum(not m.cut for m in seq) >= sum(not m.cut for m in best.steps)):
            return None
    if not natural_sequence(hand, seq) or sum(sum(m.need) for m in seq) != sum(hand):
        return None
    # Move the stronger end to the lead only if the middle trump remains
    # strictly higher. Leave any intervening cuts in their original positions.
    lead, trump, *tail = seq
    last = tail[-1]
    if (last.size == trump.size and lead.value < last.value < trump.value
            and last.value not in (57, 1729) and last.template.kind != 'cut'
            and lead.value not in (57, 1729) and lead.template.kind != 'cut'):
        swapped = (last, trump, *tail[:-1], lead)
        if natural_sequence(hand, swapped):
            seq = swapped
    diamond.clear_gold_active_plan(player)
    player.post_all_out_draw_phase = None
    active = dict(model='three_step', knowledge=knowledge, awaiting_three_reply=False)
    return post.play_next(player, room, active, seq)


def short_recovery(player, room):
    """Find a known unequal two-factor declaration with a short penalty."""
    width = len(room.field)

    def rank(card):
        return card['rank'] or 13

    def by_concat(a, b):
        x, y = str(rank(a)), str(rank(b))
        return (x + y < y + x) - (x + y > y + x)

    ordered = sorted(player.hand, key=rank, reverse=True)
    visible = sorted(ordered[:width], key=cmp_to_key(by_concat))
    assigned = {c['card_id']: 13 for c in ordered if diamond.is_joker(c)}
    number = diamond.composite_practice_cards_number(visible, assigned)
    if not diamond.beats_field(number, width, room):
        return None
    rest = ordered[width:width + max(4, len(room.deck) - width)]
    for index in range(2, len(rest)-1):
        chunks = [rest[:index], rest[index:]]
        if prod(diamond.composite_practice_cards_number(part, assigned) for part in chunks) != number:
            payload = diamond.composite_practice_all_out_payload(visible, chunks, assigned)
            return diamond.CpuAction('play_composite', payload)
    return None


def rally(player, room, fallback, ordinary):
    """Reconsider an ordinary recovery or weak re-answer within the same budget."""
    role = {3: 'block', 4: 'counter'}.get(room.completed_turns)
    width = len(room.field)
    if (not role or room.rule.key != 'std-11-n-c' or width not in TRUMPS or room.reverse_order
            or not room.opening_all_out_failed or room.last_play_kind != 'prime' or not room.has_drawn):
        return ordinary(player, room, fallback)
    resources = initial_resources(player, room)
    if (not resources or sum(resources[0]) != resources[1] + resources[2].count(None)
            or len(resources[3]) != width * (1 if role == 'block' else 2)):
        return ordinary(player, room, fallback)
    snapshot = decision_snapshot(player)
    action = ordinary(player, room, fallback)
    route = player.diamond_last_route_kind or ''
    recovering = route.endswith('-all-out') and action.kind == 'play_composite'
    if not recovering and (role == 'block' or action.kind not in ('play_prime', 'pass')
            or route not in ('platinum-fallback', 'post-all-out-kx-preserve-pass', 'post-all-out-tier-9')):
        return action
    try:
        search = Search(player, room)
        if recovering:
            baseline = len(diamond.diamond_action_consumed_cards(action))
        elif action.kind == 'pass':
            baseline = 0
        else:
            c = diamond.diamond_candidate_from_action(action)
            if not c:
                return action
            baseline = next((m for m in search.replies(search.hand) if m.value == c['number']
                             and m.need == hand_counts(c['cards'])), None)
            if baseline is None:
                return action
        short = short_recovery(player, room)
        size = len(diamond.diamond_action_consumed_cards(short)) if short else None
        move = search.compare(baseline, size)
        search.tick()
    except (OutOfTime, MasterDeadline):
        return action
    if move == baseline:
        return action
    kx.restore(player, snapshot)
    player.post_all_out_master_active = None
    player.master_public_control_active = None
    player.master_tamago_line = None
    if move == 0:
        diamond.clear_gold_active_plan(player)
        player.diamond_last_route_kind = 'AA-pass'
        return diamond.CpuAction('pass')
    if isinstance(move, int):
        return recovery.commit(player, room, 'T', 'kama', short)
    return master_tamago._emit(player, room, 'AA-' + role, [move])


def choose(cpu, room, fallback, ordinary, mode):
    if mode == 'K':
        return kx.choose(cpu, room, fallback, ordinary)
    if not getattr(cpu, 'master_maguro_rally', False):
        return ordinary(cpu, room, fallback)
    held = hold_sequence(cpu, room)
    action = rally(cpu, room, fallback, ordinary)
    if held:
        middle, seq = held
        if action.kind == 'draw':
            cpu.post_all_out_master_active = None
            cpu.diamond_last_route_kind = 'ah-middle-hold' if middle else 'ag-hold-trump'
            action = diamond.CpuAction('pass')
        if middle and action.kind == 'pass':
            cpu.master_maguro_saved = (cpu.id, room.rule.key, post.knowledge_key(cpu, room),
                                       hand_counts(cpu.hand), seq)
    return action


@lru_cache(128)
def prime_masks(table, width):
    natural = sum(1 << i for i, m in enumerate(table.templates)
                  if m.kind == 'prime' and not m.material)
    return natural, natural & ((1 << bisect_left(table.values, 3 * 10**(width-1))) - 1)


def quality_reply(book, hand, width, above, old):
    """Keep a control while preserving hand flexibility for lower-priority fallback."""
    def top(h, n, floor):
        return next((m for m in book.moves(h, n, floor, limit=30)
                     if not uses_spare_natural(m, h)), None)

    keep = top(hand, width, above)
    if not keep or 0 in old['ranks'] or 13 in old['ranks'] or sum(hand) <= 2 * width:
        return None
    four = top(hand, 4, 13111211)
    spare = subtract(hand, keep.need)
    pool = [m for m in book.moves((0,) + spare[1:13] + (0,), width, above, limit=300)
            if m.value >= old['number'] and m.template.kind == 'prime' and not m.template.material]

    def simple(move):
        n = move.need
        return sum(n[i] for i in (2, 4, 5, 6, 8, 10, 12)), -n[1], move.value

    short = set()
    for digits in range(width, 2 * width + 1):
        options = [m for m in pool if len(str(m.value)) == digits]
        if options:
            short.update((options[0], max(options, key=simple), min(options, key=lambda m: m.need[1])))

    def grade(need, value):
        left = subtract(hand, need)
        flex = low = 0
        for n in range(3, 10):
            table = book.tables.get(n)
            if table:
                matches = table.match((0,) + left[1:])
                all_primes, small = prime_masks(table, n)
                flex += (matches & all_primes).bit_count()
                low += (matches & small).bit_count()
        high = subtract(left, keep.need) is not None
        over = bool(four and (subtract(left, four.need) is not None or top(left, 4, 13111211)))
        pressure = min(2.3, log2(value / 10**(width - 1)) / 3.322)
        even = sum(need[i] for i in (2, 4, 5, 6, 8, 10, 12))
        score = (2*pressure + log2(1+flex) + .45*log2(1+low) + .8*bool(left[1])
                 + 1.1*sum(left[10:]) + .8*bool(left[5] and left[7]) + .85*even + 2*high + 2*over)
        return score, over

    baseline, protect = grade(counts(old['ranks']), old['number'])
    best = None
    for m in short:
        score, over = grade(m.need, m.value)
        if score > baseline and (not protect or over) and (not best or (score, m.value) > best[:2]):
            best = (score, m.value, m)
    return best[2] if best else None


def rank_reply(cpu, room, action):
    width = len(room.field)
    if (not action or action.kind != 'play_prime' or width not in (4, 5, 6)
            or room.reverse_order or not room.has_drawn or not room.opening_all_out_failed):
        return action
    old = diamond.diamond_candidate_from_action(action)
    if not old or any(diamond.is_joker(c) for c in old['cards']):
        return action
    start = perf_counter()
    book, hand = catalog(cpu, room), hand_counts(cpu.hand)
    above = int(room.last_number)
    move = quality_reply(book, hand, width, above, old)
    if getattr(room, 'maguro_am_recovered', False):
        high = next((m for m in book.moves(hand, width, above, limit=30)
                     if not uses_spare_natural(m, hand)), None)
        if high and high.value >= TRUMPS.get(width, 13111212):
            move = high
    if not move or perf_counter() - start > .15:
        return action
    candidate = bind_move(move, cpu.hand)
    return diamond.candidate_to_action(candidate) if candidate else action
