"""Public state and strategic actions. No identity, seed, target or hidden cards."""
from dataclasses import dataclass
from upper_diamond.opening_master import hand_counts
from upper_diamond.public_control import initial_resources
from .moves import getbook


def high(h):
    return h[0]+h[13]


def faces(h):
    return sum(h[10:])+h[0]


@dataclass(frozen=True,slots=True)
class Position:
    book:object
    h:tuple
    pool:tuple
    n:int
    q:tuple
    reserve:tuple
    w:int
    x:int
    reverse:bool
    drawn:bool
    turn:int
    last:int
    @property
    def can_draw(self):
        return not self.drawn and bool(self.q)

    @property
    def stage(self):
        if self.w:
            return 'defend' if self.turn==1 else 'return'
        if self.n>=20:return 'chase'
        return 'open' if self.turn==0 else 'lead'


def public(p,r):
    pool,n,q,res=initial_resources(p,r)
    assert sum(pool)==n+q.count(None)
    return Position(getbook(p,r),hand_counts(p.hand),pool,n,q,res,len(r.field),
        int(r.last_number or 0),bool(r.reverse_order),r.has_drawn,r.completed_turns,
        r.last_play_hand_before or 0)


@dataclass(frozen=True,slots=True)
class Choice:
    kind:str
    prior:float
    move:object=None
    backup:object=None
    free:bool=False
    after:bool=False
    safe:float=0.
    cover:float=0.
    quality:float=0.
    def cost(self):
        return self.move.need if self.move else (0,)*14
    def brief(self):
        m=self.move
        return dict(kind=self.kind,width=m.size if m else 0,number=str(m.value) if m else None,
            cost=m.used_count if m else 0,free=self.free,after=self.after,
            backup=str(self.backup.value) if self.backup else None,
            safe=round(self.safe,3),cover=round(self.cover,3),base=round(self.prior,4))


def offer_key(a):
    m=a.move
    return (a.prior,a.free,a.after,a.cover,a.safe,m.value if m else 0)


def shortlist(rows,cap):
    """Take the best representative first, then a second pass for alternatives."""
    distinct=set()
    options=[]
    tail=[]
    actions=set()
    for a in sorted(rows,key=offer_key,reverse=True):
        m=a.move
        key=(m.size,m.value,m.need) if m else (a.kind,)
        if key in actions:continue
        actions.add(key)
        group=(a.kind,m.size if m else 0)
        if group not in distinct:
            options.append(a)
            distinct.add(group)
        else:
            tail.append(a)
    return (options+tail)[:cap]
