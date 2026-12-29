"""Second policy iteration. Search public draw ranks and compare a live counter with a pass."""
from dataclasses import replace

from upper_diamond.kuroshio.current import augment
from . import belief, tactics


def opening(s,rows,pred,risk=.16):
    out=[]
    for a,p in zip(rows,pred):
        if a.kind=='Draw':
            v=.37*a.prior+.63*p
        elif a.kind=='Dual':
            v=.56*p+.19*a.prior+.25*a.cover
            if a.move.size==3 and a.backup.value>=tactics.KKJ:v=max(v,.972)
        elif a.kind=='Offer':
            # The invitation fails when a rival responds routinely.
            v=.61*p+.39*a.prior-risk*(1-a.safe)
        elif a.kind=='Cut':
            v=min(.59,.58*p+.42*a.prior)
        elif a.kind=='Relay':
            v=.59*p+.41*a.prior
            if a.move.size==2 and a.backup.value>=1313:v=max(v,.885)
            if a.move.size==3 and a.backup.value>=tactics.KKJ:v=max(v,.837)
        elif a.kind=='Flip':v=.87
        else:
            v=.46*p+.37*a.prior+.17*a.safe
        out.append(float(v))
    return out


def after_draw(s,rank):
    pool=s.pool
    if s.q[0] is None:pool=pool[:rank]+(pool[rank]-1,)+pool[rank+1:]
    return replace(s,h=augment(s.h,rank),pool=pool,q=s.q[1:],drawn=True)


def defensive(s,rows,nn):
    out=[.74*p+.26*a.prior for a,p in zip(rows,nn)]
    if s.w not in (2,3,4,5):return out
    top=max((a.move.value for a in rows if a.move),default=0)
    neither,free,guard,both=belief.predict(s)
    gate=tactics.TRUMPS[s.w]
    for i,a in enumerate(rows):
        if a.kind=='Refill':
            if s.can_draw:out[i]=-.1
            elif s.w in (2,4,5):
                out[i]=.57*out[i]+.43*(.70*guard+.38*neither)
            elif s.w==3:
                out[i]=.72*out[i]+.28*(.28*guard+.55*neither)
        elif a.kind=='Draw':
            if top<gate:out[i]=max(.38,out[i])
        elif a.move:
            m=a.move
            if m.value>=gate or m.cut:
                out[i]=max(out[i],.982 if a.free else .70+.11*a.quality)
            elif a.backup and a.backup.value>=gate and a.free:
                out[i]=max(out[i],.964)
            elif s.w in (2,4,5):
                out[i]*=(1-.41*(guard+both))
                if m.value==top:out[i]+=.036
            elif m.value==top:
                out[i]+=.034
    return out


def chase(rows,nn):
    out=[.68*p+.32*a.prior for p,a in zip(nn,rows)]
    for i,a in enumerate(rows):
        if a.kind=='Draw':out[i]=max(.50,out[i])
        if a.kind=='Cut':out[i]=.05
        if a.kind=='Flip':out[i]=.36
    return out
