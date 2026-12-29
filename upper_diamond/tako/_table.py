"""Registered rank search. One shared immutable knowledge index, private hand samples."""
from pathlib import Path
from functools import lru_cache
from threading import Lock
import ctypes as c
import logging
import sys
import bisect,math,random
from upper_diamond.opening_master import counts,hand_counts,subtract,Move
from upper_diamond.public_control import initial_resources,legal
from upper_diamond.tamago_moves import catalog
from upper_diamond.move_safety import natural_sequence
from upper_diamond.master_budget import check

U=c.c_uint64
I=c.c_int
LOCK=Lock()


@lru_cache(maxsize=1)
def libraries():
    """Load once, before advertising Tako. The two indexes own separate C state."""
    if sys.platform == 'win32':
        if c.sizeof(c.c_void_p) != 8 or not c.windll.kernel32.IsProcessorFeaturePresent(40):
            raise OSError("The Windows build of Tako requires x64 with AVX2")
        suffix = '.dll'
    elif sys.platform.startswith('linux'):
        suffix = '.so'
    else:
        raise OSError("Tako requires Linux x86-64 or Windows x64")
    result = {name: c.CDLL(str(Path(__file__).with_name(name + suffix)))
              for name in ('wave', 'ebb4')}
    if result['wave']._handle == result['ebb4']._handle:
        raise OSError("Tako needs separate normal and reverse libraries")
    for lib in result.values():
        for name in ('init', 'choose', 'testcost', 'exact', 'highest', 'bestplans',
                     'dangers', 'probe', 'counters', 'frontier'):
            getattr(lib, name)
    return result


@lru_cache(maxsize=1)
def available():
    try:
        libraries()
    except (OSError, AttributeError) as exc:
        logging.getLogger(__name__).warning("Tako unavailable: %s", exc)
        return False
    return True


def pack(h):
    return sum(n<<(i*4) for i,n in enumerate(h))
def unpack(h):
    return tuple((h>>(i*4))&15 for i in range(14))
def natural(t,h):
    u=list(h)
    actual=[]
    for r in t.ranks:
        k=r if u[r] else 0
        u[k]-=1
        assert u[k]>=0,(t,h,actual)
        actual.append(k)
    return Move(t,tuple(actual),counts(actual))

class Form(c.Structure):
    _fields_=[('need',U)]+[(k,I) for k in 'w v strength used special id'.split()]
class Plan(c.Structure):
    _fields_=[('ids',I*12)]+[(k,I) for k in 'n score tag safe force nodes tests maxrisk k dd top opp alt'.split()]
class Index:
    def __init__(self,b,lib):
        self.b=b
        self.rev=lib.startswith('ebb')
        self.lib=d=libraries()[lib]
        d.init.argtypes=(c.POINTER(Form),I)
        d.choose.argtypes=(U,U,c.POINTER(U),I,I,I,I,I,I,c.POINTER(Plan))
        d.testcost.argtypes=(U,U)
        d.testcost.restype=U
        d.exact.argtypes=(U,)
        d.highest.argtypes=(U,I)
        d.bestplans.argtypes=(c.POINTER(Plan),I,I)
        d.dangers.argtypes=(c.POINTER(U),I,U,I,c.POINTER(I),I)
        d.probe.argtypes=(U,U,I,I,I,c.POINTER(Plan))
        d.counters.argtypes=(U,I,I,c.POINTER(I),I)
        d.frontier.argtypes=(U,I,I,U)
        self.values=sorted({t.value for tab in b.tables.values() for t in tab.templates})
        values=self.values[::-1] if self.rev else self.values
        scale={v:i+1 for i,v in enumerate(values)}
        forms=[]
        self.templates=[None]
        # Preserve actual physical templates, including material and exponent ranks.
        # Only identical (rank demand, width, value, effect) rows are redundant.
        seen=set()
        for w,tab in b.tables.items():
            for t in (tab.templates if self.rev else reversed(tab.templates)):
                need=counts(t.ranks)
                if need[0]+sum(max(v-4,0) for v in need[1:])>2:continue
                special=1 if t.kind=='cut' else 2 if t.value==57 and t.kind=='prime' else 3 if t.value==1729 else 0
                key=(w,need,t.value,special)
                if key in seen:continue
                seen.add(key)
                # Effective digit gain relative to this display width.
                power=round(158*(math.log10(max(t.value,1))-w+1))
                if self.rev:power=round(850-620*(math.log10(max(t.value,1))-w+1))
                if (w==2 and (t.value>57 if self.rev else t.value<57)) or (w==4 and (t.value>1729 if self.rev else t.value<1729)):power=-500
                forms.append(Form(pack(need),w,scale[t.value],power,sum(need),special,len(self.templates)))
                self.templates.append(t)
        self.size=d.init((Form*len(forms))(*forms),len(forms))
        if self.size <= 0:
            raise RuntimeError(f"Tako index initialization failed: {self.size}")

    def power(self,v):
        return len(self.values)-bisect.bisect_left(self.values,v) if self.rev else bisect.bisect_right(self.values,v)
    def maxplay(self,h,w):
        return self.lib.highest(h,w)

    @lru_cache(1024)
    def probe_bytes(self,h,x,w,v):
        """Uni's mode-0 probe. Cache immutable plans keyed by index and ranks."""
        if h and 0 < w < 26 and self.maxplay(h,w) <= v:
            return bytes(Plan(nodes=1,opp=sum(unpack(x))))
        p=Plan()
        with LOCK:
            result=self.lib.probe(h,x,w,v,0,c.byref(p))
        if result<0:
            raise RuntimeError("Incomplete Uni probe")
        return bytes(p)

    def query(self,h,up,samples,field,number,n,deck,mode,limit=18):
        p=Plan()
        hands=(U*len(samples))(*samples)
        floor=self.power(int(number)) if field else 0
        out=(Plan*limit)()
        with LOCK:
            ret=self.lib.choose(pack(h),pack(up),hands,len(samples),field,floor,n,deck,mode,c.byref(p))
            assert ret>=0 and ret==p.n
            num=self.lib.bestplans(out,limit,1)
        for x in out[:num]:
            seq=[];work=h
            for i in x.ids[:x.n]:
                m=natural(self.templates[i],work)
                seq.append(m)
                work=subtract(work,m.need)
                assert work is not None
            assert x.tag==5 or sum(work)==0
            assert natural_sequence(h,seq)
            yield x,seq
    def threat(self,worlds,left,id):
        k=len(worlds);o=(I*k)()
        if self.lib.dangers((U*k)(*worlds),k,left,id,o,5) != k:
            raise RuntimeError("Incomplete Tako threat calculation")
        return list(o)
# Both native modules have separate global tables. Initialize them only
# once, including when two rooms first need the same table concurrently.
_indexes={}
def solver(b,rev):
    with LOCK:
        if rev not in _indexes:
            _indexes[rev]=Index(b,'ebb4' if rev else 'wave')
        existing=_indexes[rev]
        if existing.b is not b:
            # A rebuilt catalog with identical ordered declarations is fine.
            def rows(book):
                return [(w,tuple(table.templates)) for w,table in book.tables.items()]
            if rows(existing.b)!=rows(b):
                raise ValueError('catalog changed within a fixed-knowledge CPU worker')
        return existing

def model(pool,n,q,ns=20):
    # Opponent may draw one card before answering. Unknown draws are sampled,
    # never fetched from the room. A visible queue head is handled exactly.
    u=q.count(None)
    assert sum(pool)==n+u
    if not u:
        h=list(pool)
        if q:h[q[0]]+=1
        return tuple(h),[pack(h)]
    if u==1:return pool,[pack(pool)]
    cards=[j for j,x in enumerate(pool) for _ in range(x)]
    rng=random.Random(781949)
    base=pack(pool)
    return pool,[base-sum(1<<(4*i) for i in rng.sample(cards,u-1)) for _ in range(ns)]


from upper_diamond.opening_master import CAPACITY
from upper_diamond.master_budget import CURRENT
from time import perf_counter

def info(h):
    return h[13]+h[0],sum(h[10:])+h[0],h[1]+h[0]

def legalize(h,x):
    return x[0]+sum(max(0,a-b) for a,b in zip(x[1:],h[1:]))<=h[0]

def reason(p):
    return ('none','finish','control','cover','triple','pressure','shift','relay','challenge','reserve')[p.tag]

def choose_set(book,h,pool,n,q,res,width,number,mode,rev=False,thin=False):
    z=solver(book,rev)
    up,worlds=model(pool,n,q,12)
    size=sum(h)
    hand=pack(h)
    max_unknown=pack(CAPACITY)-hand
    pressure=mode&1
    defend=mode&2
    choices=[]
    limit=7 if thin else 22
    for ix,(p,seq) in enumerate(z.query(h,up,worlds,width,number,n,len(q),mode,limit)):
        m=seq[0]
        if p.tag==1:
            return (p.score,seq,'finish',dict(tag=1))
        if choices and ix>3 and p.score<choices[0][0]-2600:break
        if p.tag==5 and p.score<800 and choices:break
        full=p.tag!=5
        sc=p.score
        exposed=0
        # Price the pass branch separately. Materials can appear immediately.
        # After a non-cut the rival may recover the whole prior queue. After
        # a cut the rival still cannot draw until a non-cut is exposed.
        possible=pack(pool); stock=list(q); locked=list(res)
        if full:
            remaining=hand
            for j,v in enumerate(seq[:-1]):
                check()
                remaining-=pack(v.need)
                stock.extend(v.physical[v.size:])
                locked.extend(v.physical[:v.size])
                if v.cut:
                    stock.extend(locked);locked=[]
                    continue
                plus=possible
                if stock and stock[0]!=None:plus+=1<<(stock[0]*4)
                terminal=(j==len(seq)-2)
                if terminal or p.tag==2:
                    top=z.maxplay(plus,v.size)
                    if top>z.power(v.value):
                        sc-=2000 if p.force else 350
                        exposed+=1
                else:
                    over=next((u for u in seq[j+1:-1] if u.size==v.size and (u.cut or z.power(u.value)>z.power(v.value))),None)
                    if over and not over.cut and z.maxplay(plus,v.size)>=z.power(over.value):
                        sc-=1300 if p.force else 350
                        exposed+=1
                possible+=sum(1<<(4*u) for u in stock if u!=None)
                stock=locked;locked=[]
        # In addition to possible maxima, check short known finish sequences.
        risks=[]
        if not m.cut:
            wsub=worlds[:(2 if thin else (5 if ix<4 else 3))]
            reply=hand-pack(m.need)
            if not q and m.template.material:
                wsub=[v+(1<<(4*m.physical[m.size])) for v in wsub]
            if q and len(q)>1 and q[1]!=None: # next guaranteed card for our re-reply
                reply+=1<<(4*q[1])
            risks=z.threat(wsub,reply,p.ids[0])
            loss=sum((0,0,1600,4550,10000)[v] for v in risks)//len(risks)
            # If a high reply can be overtaken, opponents need never be
            # granted a free lead. The fourth level is an immediate finish.
            if full and p.tag==3 and not exposed and p.force and max(risks)<4:
                loss//=5
            sc-=loss
            if p.tag==5:
                sc+=220 if m.size>n+1 else 0
                if width and defend:sc+=int(m.size>=3)*min(420,int(90*math.log10(max(1,m.value))))
                if not width and m.size>=10 and n>=16:sc+=450
        if full and p.tag==4 and defend and not width:sc-=280
        if p.tag==9 and n<11:sc-=800
        if mode&1024 and p.tag in (2,3,4,6,7) and not m.cut and q:
            # If the opponent uses the turn to pick up cards, demand a
            # genuine follow-up. Never reward spending K without a tail.
            exposed_trump=m.need[1 if rev else 13]+m.need[0]
            if not exposed and exposed_trump and n>=12:
                sc+=500 if p.tag in (3,4,6,7) else 900
        if p.tag in (6,7) and (width or not q):
            sc-=1000 if p.safe<500 else 200
        if p.tag in (6,7) and mode&64 and not width and n>12 and q and not exposed:
            sc+=1200
        if p.tag in (6,7) and mode&128 and p.safe<400:sc-=1450
        diag=dict(tag=p.tag,base=p.score,force=p.force,exposed=exposed,safe=p.safe,backup=p.alt,risk=risks)
        choices.append((sc,seq,reason(p),diag))
        if sc>=12190 and not exposed:break
    if width and mode&16 and width<=10 and n>=8 and size>width and (not choices or choices[0][0]<10700):
        block=challenge(z,h,pool,n,q,res,width,number,up,worlds,mode)
        if block:choices.append(block)
    if not thin and mode&256:return refine(z,h,pool,n,q,res,mode,choices)
    return max(choices,key=lambda x:x[0],default=(0,[],'nothing',{}))

def change(book,h,pool,n,q,res,width,number,mode,rev):
    if width and (width!=4 or (number<=1729 if rev else number>=1729)):return None
    t=next(t for t in book.tables[4].templates if t.value==1729 and t.kind=='prime')
    if not legalize(h,counts(t.ranks)):return None
    m=natural(t,h);left=subtract(h,m.need)
    if not sum(left):return (15000,[m],'finish',dict(tag=1))
    other=solver(book,not rev)
    up,worlds=model(pool,n,q,12)
    value=other.power(1729)
    risks=other.threat(worlds[:5],pack(left),next(i for i,t in enumerate(other.templates) if t and t.kind=='prime' and t.value==1729))
    total=sum(v>0 for v in risks)
    # The trigger does not clear the field. Include the threat of a legal
    # four-card response before valuing a free lead in the other direction.
    future=choose_set(book,left,pool,n,q,tuple(res)+m.physical,0,None,mode,not rev,True)
    own=sum(left[:2]) if not rev else left[0]+left[13]
    deficit=(h[0]+h[13] if not rev else h[0]+h[1])
    sc=future[0]-300
    sc=max(sc,3800+own*850-deficit*410)
    sc-=sum((0,350,820,1480,2300)[x] for x in risks)
    if mode&32 and own>=2 and deficit<=2:
        sc+=1750 + (900 if own>=3 else 0)
    if own<=1:sc-=1400
    if n<10:sc-=1350
    if n==4 or n==3:sc-=3200
    if m.need[0]:sc-=700
    return sc,[m,*future[1]],'switch',dict(tag=6,risk=risks,after=future[0],own=own)

def assess(player,r,mode):
    check()
    b=catalog(player,r)
    pool,n,q,res=initial_resources(player,r)
    h=hand_counts(player.hand)
    field=len(r.field)
    rev=bool(r.reverse_order)
    a=choose_set(b,h,pool,n,q,res,field,r.last_number,mode,rev)
    if a[0]<(10000 if mode&32 else 9400) and not mode&4:
        alt=change(b,h,pool,n,q,res,field,r.last_number,mode,rev)
        if alt and alt[0]>a[0]:a=alt
    check()
    return a,(h,pool,n,q,res)

def challenge(z,h,pool,n,q,res,w,number,up,worlds,mode):
    """Avoid losing to a three-step plan without paying a whole extra trump
       when a cheaper reply also beats the likely middle. Upper-bound variant
       assumes all unseen ranks may belong to the opponent."""
    ids=(I*130)();floor=z.power(number)
    hand=pack(h)
    size=z.lib.counters(hand,w,floor,ids,130)
    if not size:return None
    u=q.count(None)
    if u and u<=8:
        unseen=[r for r,v in enumerate(pool) for _ in range(v)]
        b=pack(pool);rng=random.Random(81293)
        possible=[b-sum(1<<(4*r) for r in rng.sample(unseen,u)) for _ in range(20)]
    else:possible=[pack(pool)]
    table=CounterFrontier(z,w,floor,hand,possible)
    peak=max(table,default=0)
    hi=z.templates[ids[0]]
    top=z.power(hi.value)
    seen=set();best=None
    # A play reaching an opponent's chosen middle is enough to force
    # replanning. Protected tails and a known finish score above this.
    for j,id in enumerate(ids[:size]):
        t=z.templates[id]
        m=natural(t,h)
        left=subtract(h,m.need)
        if m.need in seen:continue
        seen.add(m.need)
        if j>=85 and not m.cut:continue
        power=z.power(m.value)
        beat=sum(v<=power for v in table)
        hit=(beat/len(table)) if table else 0.
        rate=sum(power>=z.maxplay(a,w) for a in worlds[:4])/len(worlds[:4])
        kx,face,ax=info(left);kcost=m.need[0]+m.need[1 if z.rev else 13]
        gain=min(1,math.log10(max(2,t.value))/max(2,2*w))
        quality=int(1650*(gain if not z.rev else 1-gain))
        rank=max(0,1300-j*145)
        score=3300+quality+rank+int(hit*2000)+int(rate*1000)
        score-=kcost*320+m.need[0]*270
        if power==top:score+=420
        if n>=12 and mode&512:
            score-=kcost*970+m.need[0]*440
            if table and hit>.72:score+=500
            if not table and rate<.8 and not m.cut:score-=1000
            if len(table)>2 and hit<.35 and not m.cut:score-=1400
            if m.need[13]==m.need[0]==0 and rate>.75:score+=750
            if not m.need[0] and not m.need[13] and power>floor:score+=min(450,m.used_count*60)
        if not table and mode&128 and n>=16:score+=650
        if mode&2048 and n>=10:
            if table and hit>=.75:score+=650
            if (not table or hit>=.75) and kcost==0:score+=450
            if not table and rate<.45 and kcost:score-=660
        if table and power>=peak:score+=650
        if m.cut:score+=2000
        if t.value==1729:continue
        if best is None or score>best[0]:
            best=score,[m],'challenge',dict(tag=8,frontier=len(table),covered=beat,top=power==top,safe=int(rate*1000))
    return best

def CounterFrontier(z,w,floor,hand,possible):
    return [v for x in set(possible) if (v:=z.lib.frontier(x,w,floor,hand))]

def worlds_of(pool,n,q,count=5):
    """Stratify the hidden allocation separately from the player's own RNG."""
    u=q.count(None);base=pack(pool)
    if not u:return [(base,q)]
    rng=random.Random(3362)
    cards=[r for r,v in enumerate(pool) for _ in range(v)]
    samples=[]
    for _ in range(count):
        unknown=tuple(rng.sample(cards,u))
        samples.append((base-pack(counts(unknown)),unknown+q[u:]))
    return samples

def grade(p):
    if not p.n:return .0
    if p.tag==1:return 1.
    if p.score>=11700:return .97
    if p.score>=10400:return .86
    if p.score>=8600:return .73
    if p.score>=6500:return .59
    if p.tag in (2,3):return .41
    if p.force and p.score>3100:return .58
    return max(.08,min(.55,.06+p.score*.000095))

class Examine:
    """Compare taking the initiative with the consequences of an opposing reply."""
    def __init__(self,z,h,pool,n,q,res,mode):
        self.z=z;self.h=pack(h);self.mode=mode;self.n=n
        self.worlds=worlds_of(pool,n,q,5)
        self.all=pack(pool)+pack(counts(x for x in q if x!=None))
        self.reserve=res
        self.probe=lru_cache(None)(self._probe)
        self.count=0

    def _probe(self,h,x,w=0,v=0):
        self.count+=1
        check()
        if self.count>280:raise Exhausted
        p=Plan()
        with LOCK:
            ret=self.z.lib.probe(h,x,w,v,0,c.byref(p))
        assert ret>=0
        return p

    def utility(self,m,sc,label,diag):
        z=self.z
        mine=self.h-pack(m.need)
        if not mine:return (1.,1.)
        value=z.power(m.value)
        material=m.physical[m.size:]
        locked=self.reserve+m.physical[:m.size]
        # Stock reaches the other player before the visible lead returns.
        oppmax=self.all+pack(counts(material))
        afterpass=grade(self.probe(mine,oppmax))
        if label=='finish':afterpass=1.
        if label=='cover' and sc>=11100:afterpass=max(.94,afterpass)
        if label=='triple' and sc>=7900:afterpass=max(.85,afterpass)
        if label=='control' and sc>=6600:afterpass=max(.8,afterpass)
        if label in ('relay','shift') and sc>=7100:afterpass=max(.83,afterpass)
        if m.cut:return (max(.39,afterpass),afterpass)
        if label=='reserve':afterpass=max(.5,afterpass)
        weights=[]
        for opp,q0 in self.worlds:
            q=q0+material
            if q:
                drawn=opp+(1<<(4*q[0]))
                qnext=q[1:]
            else:
                drawn=opp
                qnext=()
            top=z.maxplay(drawn,m.size)
            if top<=value:
                weights.append(afterpass)
                continue
            held=self.probe(drawn,mine,m.size,value)
            if not held.n:
                weights.append(afterpass)
                continue
            # What if the opponent stops the rally now instead of spending it
            # on recovery? A joker or a 57 gives them an uninterrupted lead.
            def response(idx):
                t=z.templates[idx]
                reply=natural(t,unpack(drawn))
                theirs=drawn-pack(reply.need)
                if not theirs:return 0.
                if reply.cut:return max(.02,.64-.65*grade(self.probe(theirs,mine)))
                if reply.value==1729:return .22
                floor=z.power(reply.value)
                back=self.probe(mine,theirs,m.size,floor)
                go=grade(back)
                if go>=.90:return .98
                if not back.n and qnext:
                    alt=self.probe(mine+(1<<(4*qnext[0])),theirs,m.size,floor)
                    go=max(go,grade(alt)*.95)
                danger=grade(self.probe(theirs,mine))
                if go==0:return .04+.45*(1-danger)
                return min(.93,.27+.84*go-.26*danger)
            primary=response(held.ids[0])
            if held.tag==1:weights.append(0.);continue
            if held.score>=11500 and primary<.85:
                weights.append(.02);continue
            if held.score<10000:
                ids=(I*1)()
                hit=z.lib.counters(drawn,m.size,value,ids,1)
                if hit and ids[0]!=held.ids[0]:
                    strongest=response(ids[0])
                    primary=min(primary,.35*primary+.65*strongest)
            passive=.10
            if q and self.n>=12 and sc<12050:
                passive=.73 if self.mode&64 else (.12 if self.mode&128 else .40)
            if held.score>=8800:passive*=.25
            weights.append(passive*afterpass+(1.-passive)*primary)
        return sum(weights)/len(weights),afterpass

class Exhausted(Exception):pass
def refine(z,h,pool,n,q,res,mode,options):
    if not options:return (0,[],'nothing',{})
    ordered=sorted(options,key=lambda x:-x[0])
    if ordered[0][0]>=11700 or sum(h)<6:return ordered[0]
    probe=Examine(z,h,pool,n,q,res,mode)
    final=[]
    seen=set()
    start=perf_counter()
    for item in ordered:
        sc,seq,label,diag=item
        m=seq[0]
        key=(m.size,m.value,m.need)
        if key in seen:continue
        if len(seen)>=9 or (final and sc+3900<ordered[0][0]):break
        seen.add(key)
        if perf_counter()-start>.75:break
        try:
            a,b=probe.utility(m,sc,label,diag)
        except Exhausted:break
        adj=.38*sc+7100*a+750*b
        if (mode&1024) and q and n>=12:
            adj=.38*sc+5650*a+2350*b
            if b>.78 and m.need[0]+m.need[1 if z.rev else 13] and not m.cut:adj+=370
        if mode&2048 and n>=10 and not m.cut:
            adj+=min(1150,(m.need[0]*220+m.need[1 if z.rev else 13]*130)*-1 + (a-.5)*1550)
            if label=='reserve':adj+=400
        if not q and a<.2 and label not in ('challenge','pressure'):adj-=720
        if label=='challenge' and diag['covered']>0 and diag['covered']==diag['frontier']:
            adj+=420
        if label=='challenge' and diag['frontier'] and not diag['covered']:adj-=1250
        if label=='challenge' and diag['frontier'] and diag['covered']:
            adj+=560*diag['covered']/diag['frontier']
        if label=='pressure' and not m.cut:adj+=450
        final.append((int(adj),seq,label,dict(diag,expected=round(a,4),pass_value=round(b,4),prior=sc)))
    if not final:return ordered[0]
    chosen=max(final,key=lambda x:x[0])
    chosen[-1].update(probes=probe.count,options=len(final),changed=chosen[1][0]!=ordered[0][1][0])
    return chosen

def preview(book,h,pool,n,q,res,width,number,mode,rev):
    x=list(h);x[q[0]]+=1
    return choose_set(book,tuple(x),pool,n,q[1:],res,width,number,mode,rev,True)

def recovery_value(book,h,pool,n,q,res,rev,free):
    # A failed declaration gives the other side a free turn. Compare the
    # opponent's next lead with our improved hand in possible public worlds.
    z=solver(book,rev)
    scores=[]
    sim=Examine(z,h,pool,n,q,res,0)
    def run(a,b,w=0):return grade(sim.probe(a,b,w))
    for x,stock in sim.worlds:
        grab=stock[:sum(h)];unused=stock[sum(h):]
        if not grab:continue
        mine=pack(h)+pack(counts(grab))
        after=unused+res
        opponent=x+(1<<(4*after[0])) if after else x
        now=run(mine,opponent)
        danger=max(run(x,mine),run(opponent,mine))
        benefit=grab.count(0)*.21+grab.count(1 if rev else 13)*.13
        scores.append((now,danger,min(.35,benefit)))
    a,b,c=map(lambda z:sum(z)/len(z),zip(*scores))
    return dict(next_strength=round(a,3),concede=round(b,3),benefit=round(c,3),
                utility=round(.21+.46*a-.61*b+c,3))
