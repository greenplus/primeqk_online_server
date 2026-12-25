"""Kuroshio 1. Rank-based policy with a guarded opening and pursuit."""
from time import perf_counter
from dataclasses import replace
import cpu_player as cpu
from upper_diamond.opening_master import hand_counts, subtract
from upper_diamond.master_budget import CURRENT, check
from . import initiative as op


def opening_position(p, r):
    return not r.field and (not r.reverse_order) and (r.rule.key == 'std-11-n-c') and (r.completed_turns == 0 and p.id == r.first_player_id and (r.opponent_hand_count == 11) or (r.completed_turns == 1 and p.id != r.first_player_id and r.opening_all_out_failed and (r.opponent_hand_count == 24))) and (len(p.hand) == 11 + int(r.has_drawn))


def adjust(plan, h, n, power, style):
    m = plan.lead
    w = m.size
    if plan.kind == 'End':
        return plan
    # A counter with X cannot be used when another X already ended a one-card field.
    if w == 1 and plan.kind in ('Both', 'Relay') and plan.seq[1].cut:
        v = power.coverage(m) + sum((m.value < x < op.INFINITY for x in power.power(1))) / len(power.worlds)
        return replace(plan, coverage=v, value=min(v, plan.value))
    if plan.kind != 'Ready':
        return plan
    left = subtract(h, m.need)
    if not op.small(m, h, n):
        return plan
    # Estimate the chance of winning after a prepared one- or two-card offer
    # is challenged. A smaller opponent has fewer ways to sustain the attack.
    # Display and material consumption have different effects on residual size.
    if style == 'safe':
        return plan
    if n == 11:
        floor = {1: 0.6, 2: 0.555, 6: 0.67}[w]
        if sum(left) == w:
            floor += 0.025
    else:
        floor = 0.375 if w == 2 else 0.335
        if sum(left) >= 9:
            floor += 0.06
    if style == 'bold':
        floor += 0.17
    score = floor + (1.0 - floor) * plan.coverage
    if score > plan.value:
        return replace(plan, kind='Offer', value=score)
    return plan


def revolution(p, r, a):
    """Pre-draw condition from the independent Maguro entry study."""
    if not (a.kind == 'draw' and r.completed_turns == 2 and (not r.has_drawn) and (not r.field) and (not r.reverse_order) and r.maguro_paired and (not r.reserve) and (p.id == r.first_player_id) and (len(p.hand) == r.opponent_hand_count == 24) and (len(r.deck) == r.public_unknown_deck_count == 6) and (p.diamond_last_route_kind == 'post-all-out-master-unknown_draw') and (not (getattr(p, 'post_all_out_master_trace', None) or {}).get('best')) and (p.diamond_last_certainty != 'certain') and (not p.last_decision_timed_out)):
        return a
    h = hand_counts(p.hand)
    if op.kx(h) > 2 or not (h[1] + h[0] >= 5 or (h[1] == 3 and h[0] == 1 and h[3])) or (not (h[1] and h[7] and h[2] and h[9])):
        return a
    if any((getattr(p, k, None) for k in ('master_tamago_line', 'master_public_control_active', 'master_kappa_recovery', 'master_kappa_comeback', 'post_all_out_master_active', 'gold_active_plan', 'master_epsilon_generalized', 'master_epsilon_recovery'))):
        return a
    if CURRENT.get().search_deadline - perf_counter() < 0.45:
        return a
    c = cpu.diamond_1729_revolution_candidate(p, r)
    if not c or not cpu.diamond_lead_candidate_avoids_opponent_finish(c, p, r) or cpu.diamond_has_current_certain_trump(p, r, ignore_kk=True):
        return a
    check()
    p.post_all_out_draw_phase = None
    cpu.clear_gold_active_plan(p)
    p.diamond_revolution_strategy_active = True
    p.master_maguro_reason = 'Early-1729'
    act = cpu.platinum_commit_play(p, cpu.candidate_to_action(c))
    return cpu.diamond_record_action(p, act, r, 'early-1729', c)
