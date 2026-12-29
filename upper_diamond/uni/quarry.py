"""Test a different opening that still has both registered ways out."""
from upper_diamond.master_budget import check
from upper_diamond.kuroshio.initiative import Replies,plants
from upper_diamond.move_safety import special_exposed
from upper_diamond.opening_master import subtract
from .position import Choice,high,faces


def eligible(s,a):
    return (s.turn==0 and not s.w and not s.reverse and s.n==11 and a.kind=='Dual'
            and a.move.size in (4,5) and a.backup and a.free)


def options(s,a):
    assert eligible(s,a)
    yield a
    power=Replies(s.book,s.pool,s.n,s.q,96)
    for w in (4,5):
        check()
        for m,b,_,free in plants(s.book,s.h,w):
            if not free or special_exposed(b):continue
            if a.move==m and a.backup==b:continue
            yield Choice('Dual',a.prior,m,b,True,True,power.coverage(m),power.coverage(m,b),1.)


def rank(s,a,c,method):
    same=c.move.size==a.move.size
    upper=c.backup.value
    lower=c.move.value
    if method=='dominate':
        if not same or upper<a.backup.value or lower<a.move.value:return (-1,)
        return upper,lower
    if method=='guard':
        if not same:return (-1,)
        return upper,lower
    if method=='raise':
        if not same:return (-1,)
        return c.cover+.36*c.safe,upper,lower
    if method=='wide':
        return c.cover+.16*c.safe,c.safe,same
    if method=='support':
        r=subtract(s.h,c.move.need)
        return c.cover+.16*c.safe+.046*high(r)+.021*faces(r),c.cover,same
    raise KeyError(method)


def choose(s,a,d,method):
    if not eligible(s,a):return a,d
    c=max(options(s,a),key=lambda m:rank(s,a,m,method))
    if c is a:return a,d
    trace=dict(stage=s.stage,extension='lead',mode='dual/'+method,original=a.kind,original_width=a.move.size,
               original_number=str(a.move.value),original_guard=str(a.backup.value),original_cover=a.cover,
               original_safe=a.safe,changed=True,score=d['score'],**c.brief())
    return c,trace
