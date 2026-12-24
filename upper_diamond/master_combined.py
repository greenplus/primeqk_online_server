"""Compose the released opening and post-all-out patches over unchanged Diamond."""
from .opening_master import Config as OpeningConfig, choose_opening
from .post_all_out_master import Config as MateConfig, choose_post_all_out
from .second_opening_master import choose_second_opening
from .revolution_master import choose_revolution
from .master_budget import Budget, CURRENT, MasterDeadline, TimingConfig
import time
from copy import deepcopy
import cpu_player as diamond


def _choose_previous(cpu, room, diamond_choice):
    cpu.opening_master_trace = None
    cpu.post_all_out_master_trace = None
    cpu.second_opening_master_trace = None
    before_fallback = None
    if cpu.cpu_key in diamond.KAPPA_POLICY_KEYS:
        from .kappa_recovery import choose_before_diamond
        before_fallback = choose_before_diamond

    def after_opening(player, state):
        def after_second(subject, public):
            maguro = getattr(subject, 'cpu_key', None) == diamond.MASTER_MAGURO_CPU_KEY
            default = MateConfig(max_nodes=None, double_max_nodes=None,
                                 collect_candidate_diagnostics=not maguro)
            config = getattr(subject, 'post_all_out_master_config', default)
            return choose_post_all_out(subject, public, diamond_choice, config, before_fallback=before_fallback)
        return choose_second_opening(player, state, after_second)

    # choose_opening already restricts initial searches to the first player.
    # Its committed plans continue through the original Diamond executor.
    def normal(player, state):
        return choose_opening(player, state, after_opening,
                              getattr(player, 'opening_master_config', OpeningConfig()))
    return choose_revolution(cpu, room, normal)


def _choose_combined(cpu, room, diamond_choice):
    if getattr(cpu, 'cpu_key', None) == diamond.MASTER_MAGURO_CPU_KEY:
        from .maguro_recovery import with_deferred_recovery
        return with_deferred_recovery(cpu, room, diamond_choice, _select_master)
    return _select_master(cpu, room, diamond_choice)


def _select_master(cpu, room, diamond_choice):
    from .public_control import choose_public_control
    from .post_all_out_master import continue_plan as continue_post
    from .revolution_master import continue_plan as continue_revolution
    cpu.master_public_control_trace = None
    cpu.opening_master_trace = None
    cpu.second_opening_master_trace = None
    cpu.post_all_out_master_trace = None
    cpu.revolution_master_trace = None
    active = getattr(cpu, 'post_all_out_master_active', None)
    if active and (active.get('branch_certificate') or active.get('model') in
                   ('same_size_two_step_mate', 'public_control_sequence', 'double_ceiling_mate')):
        action = continue_post(cpu, room)
        if action is not None:
            return action
    active = getattr(cpu, 'revolution_master_active', None)
    if active and active.get('model') != 'three_step':
        action = continue_revolution(cpu, room)
        if action is not None:
            return action
    active = getattr(cpu, 'gold_active_plan', None)
    if (active and active.get('opening_master_type') == 'certified_win'
            and active.get('opening_master_reverse_order') == bool(room.reverse_order)):
        index = int(getattr(cpu, 'gold_plan_step_index', 0))
        steps = active.get('steps', [])[index:]
        if not room.field and index == 1 and active.get('dual_wield_pass_tail'):
            steps = active['dual_wield_pass_tail']
        ids = [str(c['card_id']) for step in steps for c in diamond.candidate_consumed_cards(step)]
        if (steps and sorted(ids) == sorted(str(c['card_id']) for c in cpu.hand)
                and diamond.candidate_is_playable(steps[0], cpu, room)):
            return _choose_previous(cpu, room, diamond_choice)
    action = choose_public_control(cpu, room)
    if cpu.cpu_key in diamond.KAPPA_POLICY_KEYS:
        if action is not None:
            cpu.master_kappa_recovery = None
            cpu.master_kappa_comeback = None
        else:
            from .kappa_recovery import continue_recovery
            from .kappa_comeback import continue_plan as continue_comeback
            action = continue_recovery(cpu, room) or continue_comeback(cpu, room)
    return action if action is not None else _choose_previous(cpu, room, diamond_choice)


def clear_interrupted_plan(cpu):
    diamond.clear_gold_active_plan(cpu)
    diamond.clear_silver_active_plan(cpu)
    cpu.post_all_out_master_active = None
    cpu.post_all_out_draw_phase = None
    cpu.revolution_master_active = None
    cpu.revolution_master_recovery = None
    cpu.master_public_control_active = None
    cpu.master_public_control_draw_finish = None
    cpu.master_kappa_comeback = None
    cpu.master_kappa_recovery = None
    # An interrupted evaluator may have partial diagnostic state, but is never
    # allowed to publish it as a complete cached decision on the next turn.
    cpu.opening_master_evaluator = None
    cpu.second_opening_master_evaluator = None


def decision_snapshot(cpu):
    # Knowledge/indexes and keyed calculation caches do not represent executed
    # actions. Copy mutable play/history state, not these large shared objects.
    shared = {'ws', 'room', 'rng', 'registered_primes', 'registered_composites',
              'registered_composite_entries', 'small_finish_index', 'prime_template_index',
              'opening_master_evaluator', 'second_opening_master_evaluator'}
    saved = {k: (v if k in shared or 'cache' in k or k.endswith('_trace') else deepcopy(v))
             for k,v in cpu.__dict__.items()}
    try:
        rng_state = cpu.rng.getstate()
    except (AttributeError, NotImplementedError):
        rng_state = None
    return saved, rng_state


def choose_combined(cpu, room, diamond_choice, *, selector=None):
    """Default production budget; master_timing_config=None opts into research."""
    from .move_safety import naturalize_action
    if selector is None:
        selector = _choose_combined
    config = getattr(cpu, 'master_timing_config', TimingConfig())
    cpu.master_budget_trace = None
    if config is None:
        return naturalize_action(cpu, selector(cpu, room, diamond_choice))
    budget = Budget(time.perf_counter(), config)
    saved, rng_state = decision_snapshot(cpu)
    budget.share_assignments = getattr(cpu, 'cpu_key', None) == diamond.MASTER_MAGURO_CPU_KEY
    token = CURRENT.set(budget)
    fallback_used = emergency = False
    old_hard = getattr(cpu, 'decision_hard_deadline', None)
    old_soft = getattr(cpu, 'decision_soft_deadline', None)

    def fallback(player, state):
        nonlocal fallback_used
        fallback_used = True
        now = time.perf_counter()
        if budget.fallback_deadline is None:
            budget.fallback_deadline = min(now+config.fallback_ms/1000, budget.total_deadline)
        # Give Diamond's normal timeout recovery the final response margin.
        # An ordinary 1500 ms search timeout must not become an emergency pass.
        margin = min(500, config.total_ms-config.search_ms-config.fallback_ms)/1000
        deadline = min(budget.fallback_deadline+margin, budget.total_deadline)
        if old_hard is not None:
            deadline = min(deadline, old_hard)
        player.decision_hard_deadline = deadline
        player.decision_soft_deadline = min(budget.fallback_deadline, old_soft) if old_soft is not None else budget.fallback_deadline
        if now >= budget.fallback_deadline or now >= deadline:
            raise diamond.CpuDecisionDeadline
        # Diamond uses its own clock; do not charge its checkpoints against
        # Master's six seconds or restart its shared fallback allowance.
        suspended = CURRENT.set(None)
        try:
            return diamond_choice(player, state)
        finally:
            CURRENT.reset(suspended)
            player.decision_hard_deadline = old_hard
            player.decision_soft_deadline = old_soft

    try:
        try:
            action = selector(cpu, room, fallback)
        except MasterDeadline:
            budget.expired = True
            clear_interrupted_plan(cpu)
            action = fallback(cpu, room)
        except diamond.CpuDecisionDeadline:
            raise
        if time.perf_counter() >= budget.total_deadline:
            raise diamond.CpuDecisionDeadline
        return naturalize_action(cpu, action)
    except diamond.CpuDecisionDeadline:
        emergency = True
        traces = {name: getattr(cpu,name,None) for name in
                  ('post_all_out_master_trace','opening_master_trace','second_opening_master_trace',
                   'revolution_master_trace')}
        cpu.__dict__.clear()
        cpu.__dict__.update(saved)
        cpu.__dict__.update(traces)
        if rng_state is not None:
            cpu.rng.setstate(rng_state)
        clear_interrupted_plan(cpu)
        post = getattr(cpu, 'post_all_out_master_trace', None)
        if post is not None:
            post['deadline_discarded_best'] = post.get('best')
            post.update(best=None, reason='MASTER_DEADLINE_PASS')
        opening = getattr(cpu, 'opening_master_trace', None)
        if opening is not None:
            opening.update(opening_master_used=False, reason='MASTER_DEADLINE_PASS')
        second = getattr(cpu, 'second_opening_master_trace', None)
        if second is not None:
            second.update(label='deadline_pass', best=None)
        revolution = getattr(cpu, 'revolution_master_trace', None)
        if revolution is not None:
            revolution.update(best=None, deadline_discarded=True)
        # Passing is legal on both free and occupied fields. Do not introduce
        # an unproved draw after a known draw/57 path was rejected.
        cpu.diamond_last_route_kind = 'master-deadline-pass'
        cpu.diamond_last_certainty = None
        cpu.diamond_last_return_probability = None
        return diamond.CpuAction('pass')
    finally:
        cpu.decision_hard_deadline = old_hard
        cpu.decision_soft_deadline = old_soft
        CURRENT.reset(token)
        cpu.last_decision_timed_out = bool(getattr(cpu, 'last_decision_timed_out', False)
                                           or budget.expired or emergency)
        cpu.master_budget_trace = dict(search_ms=config.search_ms, fallback_ms=config.fallback_ms,
            total_ms=config.total_ms, elapsed_ms=1000*(time.perf_counter()-budget.started),
            master_expired=budget.expired, fallback_used=fallback_used, emergency_pass=emergency)
