"""Uni: Coral69 with registered finishes checked before a recapture draw for the two-player standard rule."""
from functools import lru_cache
import logging


@lru_cache(maxsize=1)
def available():
    """Don't advertise the profile if native search or model loading fails."""
    from upper_diamond.tako._table import available as search_available

    if not search_available():
        return False
    try:
        from . import policy, evaluation, sentry, league, echo, thirteenth, twelfth
        from . import atoll, lagoon, belief
        evaluation.net("v2")
        league.net()
        sentry.forest()
        belief.model()
        echo.model()
        thirteenth.model()
        twelfth.model()
        lagoon.model("Sound44")
        atoll.model("Sand50")
    except Exception:
        logging.getLogger(__name__).exception("Failed to load Uni")
        return False
    return True


def choose(player, room, fallback):
    from upper_diamond.master_combined import choose_combined
    from .policy import select

    return choose_combined(player, room, fallback, selector=select)


def dispatch(player, room, validator):
    import cpu_player as cpu
    from upper_diamond.tako import verify_knowledge

    if room.players or any(c is not None for c in room.deck) or player.room is not None:
        raise ValueError("Uni requires a masked server snapshot")
    if room.rule.key != "std-11-n-c":
        raise ValueError("Uni requires the standard two-player rule")
    if not getattr(player, "nautilus_verified", False):
        player.nautilus_verified = verify_knowledge(player)

    # Use the existing Maguro knowledge, deadline and fallback on this worker
    # only. Neither the CPU registry nor the room is modified.
    key = player.cpu_key
    try:
        player.cpu_key = cpu.MASTER_MAGURO_CPU_KEY
        player.master_kuroshio_enabled = True
        player.master_kappa_recovery_trace = []
        player.master_maguro_declared = set()
        player.master_maguro_mixed = ""
        player.master_maguro_mode = "T"
        player.master_maguro_turn = room.completed_turns
        return cpu._choose_master_cpu_action(player, room, validator, choose)
    finally:
        player.cpu_key = key
        player.__dict__.pop("master_kuroshio_enabled", None)
