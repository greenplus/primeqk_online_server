"""Value of recovery in the absence of a sufficiently strong lead."""
from . import initiative as op
from . import lagoon


def recovery(h, n):
    return op.recovery_value(h, n) if n == 11 else lagoon.recovery(h, n)
