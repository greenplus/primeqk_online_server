"""Maguro (BB-1). Keep all turn state on the seat, including the post-draw choice."""
import cpu_player as diamond


def is_revolution_turn(cpu, room):
    return (cpu.cpu_key == diamond.MASTER_MAGURO_CPU_KEY and room.reverse_order
            and room.rule.key == 'std-11-n-c' and getattr(cpu, 'master_maguro_mode', 'T') == 'T')


def choose(cpu, room, fallback):
    from . import maguro_opening, maguro_mixed
    from .master_epsilon import choose_epsilon

    turn = getattr(room, 'completed_turns', -1)
    if not room.has_drawn or getattr(cpu, 'master_maguro_turn', None) != turn:
        cpu.master_maguro_turn = turn
        cpu.master_maguro_mode = maguro_opening.mode(cpu, room)
        cpu.master_maguro_mixed = ''
        cpu.master_maguro_declared = set()
        cpu.master_maguro_ax = (
            cpu.master_maguro_mode == 'T' and turn >= 2 and getattr(room, 'opening_all_out_failed', False)
            and not (room.field or room.reverse_order or room.deck or room.has_drawn or room.reserve)
            and 18 <= len(cpu.hand) <= 30
        )
        if cpu.master_maguro_mode == 'T' and getattr(room, 'maguro_paired', False):
            cpu.master_maguro_mixed = maguro_mixed.mode(cpu, room)

    def dispatch():
        return choose_epsilon(cpu, room, fallback)

    if cpu.master_maguro_mixed:
        return maguro_mixed.guard_action(cpu, room, dispatch, cpu.master_maguro_mixed)
    return dispatch()


def select_normal(cpu, room, fallback):
    if getattr(cpu, 'master_kuroshio_enabled', False):
        from .kuroshio.improved import choose
        return choose(cpu, room, fallback, select_regular)
    return select_regular(cpu, room, fallback)


def select_regular(cpu, room, fallback):
    from .master_tamago import choose as ordinary
    if cpu.master_maguro_mode != 'T':
        from . import maguro_opening
        return maguro_opening.choose(cpu, room, fallback, ordinary, cpu.master_maguro_mode)
    if cpu.master_maguro_mixed:
        from . import maguro_mixed
        return maguro_mixed.choose(cpu, room, fallback, ordinary, cpu.master_maguro_mixed)
    return ordinary(cpu, room, fallback)
