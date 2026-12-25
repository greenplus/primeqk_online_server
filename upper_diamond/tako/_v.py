from upper_diamond import kappa_recovery as recovery
from upper_diamond.opening_master import bind_move
from upper_diamond.tamago_moves import catalog
from upper_diamond.public_control import legal
from ._mark import action
import cpu_player as cpu
from . import _table as flow
VERSIONS={"V": 2048+256+512+186}

def select(player,r,fb):
    who=player.master_maguro_variant
    mode=VERSIONS[who]
    (val,line,label,diag),(h,pool,n,q,res)=flow.assess(player,r,mode)
    m=line[0] if line else None
    hand=sum(h);field=len(r.field)
    draw=bool(q) and not r.has_drawn
    rev=r.reverse_order;high=1 if rev else 13
    k=h[high]+h[0]
    more=q and q[0] in (0,high)
    player.master_maguro_detail=dict(score=val,line=[x.summary() for x in line],**diag)
    def play(move,reason):
        assert legal(move,r)
        c=bind_move(move,player.hand)
        assert c
        x=recovery.commit(player,r,'n',reason,cpu.candidate_to_action(c),candidate=c)
        return action(player,r,reason,x)
    def take():
        return action(player,r,'draw',cpu.CpuAction('draw'))
    def recover():
        x=recovery.all_out(player,r,'n',inside_selector=False)
        if x:return action(player,r,'recover' if field else 'allout',x)
    if draw and q[0]!=None and val<10900 and hand<33:
        forecast=flow.preview(catalog(player,r),h,pool,n,q,res,field,r.last_number,mode,rev)
        player.master_maguro_detail.update(pickup=forecast[0],pickup_reason=forecast[2])
        if forecast[1] and (forecast[2]=='finish' or (forecast[0]>=max(10100,val+820)) or
                (forecast[0]>=max(5800,val+2100) and val<7650)):
            return take()
    if m and (label=='finish' or val>=9050 or (label=='switch' and val>=4950)
                   or (label=='challenge' and diag.get('frontier') and diag['covered']==diag['frontier'] and val>=7300)):
        return play(m,label)
    if draw and hand<30 and (q[0] is None or more or (q[0]==11 and not rev and k>=2)):
        if not(field and n<=6 and val>=6200 and not more):
            return take()
    if m and label=='challenge' and (val>=4200 or diag.get('covered',0)>0):return play(m,'challenge')
    if m and (val>=(5750 if mode&1024 else 6500) or label=='switch' and val>=3700):
        return play(m,label)
    reachable=sum(x in (0,high) for x in q[:hand])
    idea=None
    if q and (reachable or (q.count(None)>=2 and hand>=14)) and n>=10 and hand<=31 and (not m or val<5900):
        idea=flow.recovery_value(catalog(player,r),h,pool,n,q,res,rev,not field)
        player.master_maguro_detail['recovery']=idea
    if field:
        if draw and (not m or val<1600) and hand<=29:return take()
        if idea and (not m or (mode&2048 and idea['utility']>.39 and not diag.get('covered') and val<4000 and diag.get('safe',0)<200)):
            if hand>=field+2 and (reachable or not m):
                x=recover()
                if x:return x
        if m and (diag.get('safe',0)>=400 or diag.get('backup',0)>=800 or n<12 or not q):
            return play(m,'block')
        # Prevent a second lead. Passing to buy cards loses to many three-step hands.
        if m and (mode&2 or (r.completed_turns<=5 and n>=12) or val>1950):
            return play(m,'disrupt')
        if q and hand>=field+2 and n>9 and (reachable or (q.count(None)>=3 and hand<25 and not m)):
            x=recover()
            if x:return x
        if m:return play(m,'reply')
        return action(player,r,'pass',cpu.CpuAction('pass'))
    if draw and hand<=26 and (not m or val<1900):return take()
    if idea and idea['utility']>.39 and (reachable or (not mode&1024 and idea['benefit']>=.1)):
        x=recover()
        if x:return x
    if q.count(None)>=2 and hand>=19 and val<5900 and h[5] and h[7] and not mode&1:
        cut=next(t for t in catalog(player,r).tables[2].templates if t.value==57 and t.kind=='prime')
        return play(flow.natural(cut,h),'cycle')
    if m and (val>=(3350 if mode&1 else 4800) or (idea and idea['concede']>=.7 and (val>=1800 or mode&1024))):
        return play(m,label)
    if q and hand<=26 and (reachable or (q.count(None)>=2 and hand>=13 and not mode&1 and (k<3 or val<3500))):
        if m and idea and idea['utility']<.08 and n>=10:return play(m,'initiative')
        x=recover()
        if x:return x
    if m:return play(m,'lead')
    return recover() or action(player,r,'pass',cpu.CpuAction('pass'))
