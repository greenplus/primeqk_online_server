"""Choose only by public position inside the shared Master time budget."""
from . import shoal, filtering, defense, flow, lagoon, reef


def choose(p, r, f, ordinary):
    if shoal.opening_position(p, r):
        return filtering.lead(p, r)
    if (a := defense.defend(p, r)):
        return a
    if (a := flow.compete(p, r)):
        return a
    if (a := lagoon.retry(p, r)):
        return a
    if (a := reef.react(p, r)):
        return a
    return shoal.revolution(p, r, ordinary(p, r, f))
