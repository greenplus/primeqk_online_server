"""Return a short opening before allowing a free-field finish."""


def opening_reply(p, r):
    t, w = (r.completed_turns, len(r.field))
    return not r.reverse_order and w and (t == 1 and p.id != r.first_player_id or (t == 2 and p.id == r.first_player_id and r.opening_all_out_failed and (len(p.hand) >= 22)))
