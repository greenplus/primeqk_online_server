"""Short minimax search once the entire draw queue is public.

No room object, opponent identity, private hand or trial generator. Every rank
is inferred by conservation. Threats and branches use the common books. The
candidate cap and an approximate concession make this a heuristic, not proof.
"""
from typing import NamedTuple
from time import perf_counter
from functools import lru_cache
from upper_diamond.master_budget import CURRENT,check
from upper_diamond.opening_master import subtract,counts,CAPACITY
from upper_diamond.tako import _table as tab
from . import surge
from upper_diamond.kuroshio.current import augment


class State(NamedTuple):
    hand:tuple
    other:tuple
    queue:tuple
    table:tuple
    width:int
    value:int
    rev:bool
    drawn:bool


def root(s):
    if any(k is None for k in s.q) or s.n!=sum(s.pool):raise ValueError('Stock is not public')
    state=State(s.h,s.pool,s.q,s.reserve,s.w,s.x,s.reverse,s.drawn)
    assert subtract(subtract(CAPACITY,s.h),s.pool)==counts(s.q+s.reserve)
    return state


def draw(t):
    assert not t.drawn and t.queue
    return t._replace(hand=augment(t.hand,t.queue[0]),queue=t.queue[1:],drawn=True)


def legal(t,m):
    if t.width==0:return True
    if t.width!=m.size:return False
    if m.template.kind=='cut':return True
    return m.value<t.value if t.rev else m.value>t.value


def advance(t,m):
    # Return the state as seen by the next actor, and whether that actor changed.
    if m is None or m=='buy':
        hand=t.hand
        q=t.queue
        if m=='buy':
            # Large invalid formula as a possible concession. The actual caller
            # may keep the existing recovery, but this search never initiates one.
            k=min(sum(hand),len(q))
            hand=tuple(a+b for a,b in zip(hand,counts(q[:k])))
            q=q[k:]
        return State(t.other,hand,q+t.table,(),0,0,t.rev,False),True
    assert legal(t,m)
    rem=subtract(t.hand,m.need)
    assert rem is not None
    imm=t.queue+tuple(m.physical[m.size:])
    locked=t.table+tuple(m.physical[:m.size])
    if m.cut:
        return State(rem,t.other,imm+locked,(),0,0,t.rev,False),False
    flip=m.value==1729 and m.template.kind=='prime'
    return State(t.other,rem,imm,locked,m.size,m.value,not t.rev if flip else t.rev,False),True


def options(t):
    yield False,t
    if not t.drawn and t.queue:yield True,draw(t)


def key(m):
    if not m or m=='buy':return m
    return (m.size,m.value,m.need,m.template.kind,m.physical)


class Reader:
    def __init__(self,s,seconds=.93):
        self.b=s.book
        self.stop=min(CURRENT.get().search_deadline-.62,perf_counter()+seconds)
        self.nodes=0
        self.probe=lru_cache(None)(self._probe)
        self.moves=lru_cache(None)(self._moves)
        self.leaf=lru_cache(None)(self._leaf)
        self.values={}
        self.colors=[tab.solver(self.b.base,False),tab.solver(self.b.base,True)]
        self.flip=next(t for t in self.b.tables[4].templates if t.value==1729 and t.kind=='prime')

    def release(self):
        # Break the cycles between the bounded search and its per-call caches.
        for fn in ('probe','moves','leaf'):
            func=getattr(self,fn)
            func.cache_clear()
            delattr(self,fn)
        self.values.clear()

    def tick(self):
        check()
        self.nodes+=1
        if self.nodes>2350 or perf_counter()>=self.stop:raise tab.Exhausted

    def _probe(self,hand,other,rev,w=0,x=0):
        self.tick()
        z=self.colors[rev]
        if not hand or sum(hand)==0:return 1.
        if not w and self.b.tail(hand):return 1.
        plan=tab.Plan.from_buffer_copy(z.probe_bytes(tab.pack(hand),tab.pack(other),w,z.power(x) if w else 0))
        if plan.tag==1:return 1.
        return tab.grade(plan)

    def _moves(self,t,k):
        self.tick()
        z=self.colors[t.rev]
        upper,worlds=tab.model(t.other,sum(t.other),t.queue,1)
        moves={}
        def add(m):
            if m and legal(t,m):moves.setdefault(key(m),m)
        if not t.width:
            line=self.b.tail(t.hand)
            if line:return (line[0],)
        for plan,seq in z.query(t.hand,upper,worlds,t.width,t.value,sum(t.other),len(t.queue),surge.MODE,2*k+4):
            if not seq:continue
            add(seq[0])
            if seq[0].need==t.hand:return (seq[0],)
            if len(moves)>=k:break
        if t.width:
            # Include the highest registered reply even when plan search favours a partition.
            ids=(tab.I*8)()
            n=z.lib.counters(tab.pack(t.hand),t.width,z.power(t.value),ids,len(ids))
            for i in ids[:min(n,4)]:
                m=tab.natural(z.templates[i],t.hand)
                if m.need==t.hand and legal(t,m):return (m,)
                if i==ids[0] or len(moves)<k:add(m)
        if t.width in (0,4) and tab.legalize(t.hand,counts(self.flip.ranks)):
            add(tab.natural(self.flip,t.hand))
        if t.width in (0,2) and t.hand[5] and t.hand[7]:add(tab.natural(self.b.cut57(),t.hand))
        if t.width==1 and t.hand[0]:add(tab.natural(self.b.cutx(),t.hand))
        return tuple(moves.values())

    def _leaf(self,t):
        """Evaluate a legal answer, including a known improving draw and its opportunity cost."""
        self.tick()
        perspective=surge.key_cards(t.hand,t.rev)-surge.key_cards(t.other,t.rev)
        score=0.
        for picked,state in options(t):
            ours=state.hand
            q=state.queue
            threat=augment(t.other,q[0]) if q else t.other
            a=self.probe(ours,threat,t.rev,t.width,t.value)
            if a==1.:return 1.
            b=self.probe(t.other,ours,t.rev)
            if q:b=max(b,.98*self.probe(threat,ours,t.rev))
            if a>.0:
                v=.16+.75*a+.16*(.55-b)+.017*max(-3,min(3,perspective))
                if a>=.93:v=max(v,.906)
                if a>=.85 and b<.74:v=max(v,.83)
                score=max(score,v-.005*picked)
            if t.width:
                # Passing may itself be useful when a free-field exit is ready.
                free=self.probe(ours,t.other,t.rev)
                score=max(score,(1.-b)*(.43+.50*free))
        return max(.012,min(score,.987))

    def value(self,t,m,depth):
        after,changed=advance(t,m)
        if m and m!='buy' and m.need==t.hand:return 1.
        v=self.visit(after,depth-1) if depth>1 else self.leaf(after)
        return .002+.996*(1.-v if changed else v)

    def visit(self,t,depth):
        cached=self.values.get((t,depth))
        if cached is not None:return cached
        self.tick()
        v=.0
        for picked,state in options(t):
            moves=self.moves(state,4 if depth>1 else 3)
            for m in moves:
                u=self.value(state,m,depth)
                if u==1:return u
                v=max(v,u)
            if t.width or not moves:
                v=max(v,self.value(state,None,depth))
            if state.width and state.queue and sum(state.hand)>=state.width+2:
                v=max(v,self.value(state,'buy',depth))
        self.values[t,depth]=v
        return v

    def roots(self,t,reason,m):
        original='buy' if reason=='Recover' else None if reason in ('Draw','Pass') else m
        out=[]
        for pulled,st in options(t):
            moves=list(self.moves(st,7))
            if t.width or not moves:moves.append(None)
            if not pulled and reason!='Draw':
                moves=[original]+[q for q in moves if key(q)!=key(original)]
            for a in moves:
                old=pulled if reason=='Draw' else (not pulled and key(a)==key(original))
                out.append((pulled,st,a,old))
        return out

    def start(self,t,reason,m):
        rows=self.roots(t,reason,m)
        if len(rows)<=1:return
        assert any(x[3] for x in rows)
        complete=None
        for depth in (2,3):
            try:
                data=[(self.value(state,a,depth),old,pulled,a) for pulled,state,a,old in rows]
            except tab.Exhausted:break
            complete=(depth,data)
            if max(v for v,old,_,_ in data if old)>.978:break
            # Root with many branches: retain the alternatives that can still change the choice.
            if depth==2:
                selected=sorted(zip(data,rows),key=lambda x:-x[0][0])
                rows=[r for idx,(d,r) in enumerate(selected) if idx<4 or r[3]]
        return complete


def choose(s,reason,m,d,mode):
    if (s.turn<2 or s.n!=sum(s.pool) or None in s.q or d.get('branch') or
            reason=='finish' or not s.w and reason in ('Recover','Pass') or
            reason not in ('Draw','Pass','Recover') and (m is None or m.need==s.h)):
        return reason,m,d
    reader=Reader(s)
    try:
        res=reader.start(root(s),reason,m)
    except tab.Exhausted:return reason,m,d
    finally:reader.release()
    if not res:return reason,m,d
    depth,rows=res
    old=max(v for v,ref,_,_ in rows if ref)
    top=max(rows,key=lambda x:(x[0],x[1]))
    value,same,pick,action=top
    gain=value-old
    if same:return reason,m,d
    if mode=='strict':
        if gain<.18 or value<.69 or old>.74:return reason,m,d
    elif gain<.093 or value<.335 or old>.806:return reason,m,d
    if action=='buy':return reason,m,d
    target='Draw' if pick else 'Pass' if action is None else 'public'
    diag=dict(stage='middle',score=round(value*10000),plan=target,
              endgame=dict(original=reason,before=round(old,4),after=round(value,4),depth=depth))
    return target,action if target=='public' else None,diag
