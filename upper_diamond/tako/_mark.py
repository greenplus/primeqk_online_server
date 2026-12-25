def action(player,r,label,act):
    player.master_maguro_reason=label
    player.diamond_last_route_kind='N-'+label
    player.diamond_last_certainty='heuristic'
    player.diamond_last_return_probability=None
    return act
