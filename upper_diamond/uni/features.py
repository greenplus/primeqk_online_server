"""Sparse binary features. Strategic actions never contain an unknown number."""
from hashlib import sha256
from .position import high,faces
from .tactics import GATES, TRUMPS, KKJ, KQK
from upper_diamond.tamago_moves import kkj_gap
from upper_diamond.opening_master import subtract

STAGES=('open','defend','chase','lead','return')
KINDS=('Draw','Offer','Direct','Dual','Relay','End','Flip','Cut','Block','Contest','Pin','Refill')
LABELS=[]
INDEX={}


def block(key,size):
    INDEX[key]=(len(LABELS),size)
    LABELS.extend(f'{key}_{i}' for i in range(size))

for k,n in [('left',56),('pool',56),('paid',56),('stage',len(STAGES)),('field',13),
            ('height',10),('drawn',2),('otherdraw',2),('size',16),('opponent',17),
            ('keys',6),('faces',9),('gap',4),('opp_faces',13),('opp_keys',7),
            ('kind',len(KINDS)),('width',13),('digits',10),('left_n',15),
            ('left_keys',6),('left_faces',8),('left_gap',4),('left_odd',9),
            ('cost',7),('value',11),('guard',11),('ready',4),('safe',11),('cover',11),
            ('quality',11),('prior',11),('flags',24),('stage_width',len(STAGES)*13),
            ('stage_kind',len(STAGES)*len(KINDS)),('kind_width',len(KINDS)*13)]:
    block(k,n)
SCHEMA=sha256(repr(LABELS).encode()).hexdigest()


def idx(key,v):
    base,n=INDEX[key]
    return base+min(n-1,max(0,int(v)))


def unary(key,h):
    start=INDEX[key][0]
    return tuple(start+i*4+j for i,n in enumerate(h) for j in range(n))


def level(x,w):
    if not x or not w:return 0
    if w==3:
        return 1+sum(x>=i for i in (1000,10000,50000,100000,131011,131111,KQK,KKJ,KKJ+1))
    if w==2:
        return 1+sum(x>=i for i in (57,100,999,1011,1111,1213,1310,1312,1313))
    return min(10,1+len(str(x))-w+int(x>=TRUMPS.get(w,10**(2*w))))


def base_features(s):
    h=s.h
    return unary('left',h)+unary('pool',s.pool)+(
        idx('stage',STAGES.index(s.stage)),idx('field',s.w),idx('height',level(s.x,s.w)),
        idx('drawn',s.drawn),idx('otherdraw',s.last==12),idx('size',sum(h)),
        idx('opponent',s.n),idx('keys',high(h)),idx('faces',faces(h)),idx('gap',kkj_gap(h)),
        idx('opp_faces',faces(s.pool)),idx('opp_keys',high(s.pool)))


def delta(s,a):
    """Remove only disappearing rank thresholds. All other state rows are shared."""
    m=a.move
    cost=a.cost()
    left=subtract(s.h,cost)
    assert left is not None
    gone=tuple(4*i+j for i,k in enumerate(cost) if k for j in range(left[i],s.h[i]))
    w=m.size if m else 0
    v=m.value if m else 0
    c=a.backup.value if a.backup else 0
    stage=STAGES.index(s.stage)
    kind=KINDS.index(a.kind)
    flags=(v>=GATES.get(w,10**26),v>=TRUMPS.get(w,10**26),s.x>=GATES.get(w,10**26),
        v>=KKJ and w==3,v>=KQK and w==3,c>=TRUMPS.get(w,10**26),s.n==w,
        s.n+1==w,w>s.n+1,sum(left)>w,sum(left)==w,sum(left)<w,bool(cost[0]),
        bool(cost[13]),bool(left[5] and left[7]),bool(s.h[5] and s.h[7]),
        bool(m and m.cut),bool(m and m.template.kind=='composite'),
        s.x<50000 and w==3,s.n>=20,s.n==11,s.turn==1,s.can_draw,bool(s.book.tail(s.h)))
    add=unary('paid',cost)+(
        idx('kind',kind),idx('width',w),idx('digits',len(str(v))-w if w else 0),
        idx('left_n',sum(left)),idx('left_keys',high(left)),idx('left_faces',faces(left)),
        idx('left_gap',kkj_gap(left)),idx('left_odd',sum(left[i] for i in (0,1,3,7,9,11,13))),
        idx('cost',sum(cost)-w),idx('value',level(v,w)),idx('guard',level(c,w)),
        idx('ready',int(a.free)+2*int(a.after)),idx('safe',a.safe*10),idx('cover',a.cover*10),
        idx('quality',a.quality*10),idx('prior',a.prior*10),idx('stage_width',13*stage+w),
        idx('stage_kind',len(KINDS)*stage+kind),idx('kind_width',13*kind+w)
    )+tuple(idx('flags',i) for i,f in enumerate(flags) if f)
    return gone,add


def active(s,a):
    gone,add=delta(s,a)
    missing=set(gone)
    return [i for i in base_features(s) if i not in missing]+list(add)
