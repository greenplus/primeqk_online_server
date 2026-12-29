"""Long-hand play: re-evaluate plans, public stock, tempo and counterplay."""
from time import perf_counter

from . import surge
from upper_diamond.tako import _table as tab
from upper_diamond.master_budget import CURRENT
from upper_diamond.opening_master import subtract
from upper_diamond.move_safety import special_exposed


def planned(s):
    b=s.book.base
    h,pool,n,q,res,w,x,rev=s.h,s.pool,s.n,s.q,s.reserve,s.w,s.x,s.reverse
    start=perf_counter()
    stop=min(CURRENT.get().search_deadline-.5,start+.75)
    z=tab.solver(b,rev)
    opts=surge.candidate_set(b,h,pool,n,q,res,w,x,rev,26)
    if opts and opts[0][2]=='finish':return opts[0]
    if w or n>13:
        alt=tab.choose_set(b,h,pool,n,q,res,w,x,186|512|2048,rev)
        if alt[1] and all(a[1][0]!=alt[1][0] for a in opts):
            opts.append(alt)
    opts.sort(key=lambda a:-a[0])
    if opts and opts[0][0]>=11600 and opts[0][2] in ('cover','control') and not opts[0][3].get('exposed'):
        if n>opts[0][1][0].size+2:return opts[0]
    model=surge.Forecast(z,h,pool,n,q,stop)
    rows=[]
    for prior,seq,route,info in opts[:11]:
        m=seq[0]
        if rows and prior+4100<opts[0][0]:break
        if special_exposed(m,rev) and len(opts)>1:continue
        try:
            _,_,_,forecast=model.score((prior,seq,route,dict(info)))
        except tab.Exhausted:break
        peace=forecast['pass_value']
        keep=forecast['expected']
        tactical=seq[1:] and sum(t.used_count for t in seq)==sum(h)
        adjusted=prior*.43+keep*6200+peace*1080
        spare=subtract(h,m.need)
        if not m.cut:
            adjusted+=160*(surge.key_cards(spare,rev)-surge.key_cards(m.need,rev))*(1-keep)
        if tactical and info.get('safe',0)>920 and route in ('cover','control','triple'):
            adjusted+=430
        if w and not tactical and n<=w+1 and info.get('safe',0)<400:
            adjusted-=1100
        rows.append((int(adjusted),seq,route,forecast))
    best=max(rows,key=lambda a:a[0]) if rows else (opts[0] if opts else (0,[],'empty',{}))
    flip=None
    if best[0]<9600 and perf_counter()<stop:
        flip=tab.change(b,h,pool,n,q,res,w,x,42,rev)
        if flip:
            diff=surge.key_cards(h,not rev)-surge.key_cards(pool,not rev)*n/sum(pool)
            value=flip[0]+int(diff*390)+500*(surge.key_cards(h,rev)<=2 and n>=16)
            if flip[2]=='finish' or value>best[0]:
                best=(value,*flip[1:])
    return best


def choose(s):
    value,seq,label,info=planned(s)
    h,n,w,q,rev=s.h,s.n,s.w,s.q,s.reverse
    m=seq[0] if seq else None
    size=sum(h)
    diag=dict(score=value,plan=label,safe=info.get('safe'),expected=info.get('expected'),
              pass_value=info.get('pass_value'),width=m.size if m else w)
    if 'shore' in info:
        diag.update({k:info[k] for k in ('shore','shore0','shift','origin','choices')})
    if m:
        diag.update(number=str(m.value),cost=m.used_count)
    if m and (label=='finish' or value>=10800 or label=='switch' and value>=4900):
        return label,m,diag
    if s.can_draw and size<33:
        if m and info.get('safe',0)>=905 and value>=8800 and label in ('cover','control','triple'):
            return label,m,diag
        if q[0] is not None or (m and 6000<=value<10200):
            limit=min(perf_counter()+.35,CURRENT.get().search_deadline-.4)
            pickup=surge.draw_value(s.book.base,h,s.pool,n,q,s.reserve,w,s.x,rev,limit)
            diag.update(pickup=pickup)
            if pickup is not None and (pickup>=15000 or pickup>=max(6150,value+(660 if q[0] is not None else 1050))):
                return 'Draw',None,diag
        if not m or value<1800 or (value<9160 and q[0] in (None,0,1 if rev else 13)
                and not(w and n<=6 and value>=6300 and q[0] is None)):
            return 'Draw',None,diag
    if m and (value>=6020 or label=='switch' and value>=3800):
        return label,m,diag
    if not w and not rev and size>=14 and q.count(None)>=2 and h[5] and h[7]:
        return 'Cycle',tab.natural(s.book.cut57(),h),diag
    if q and n>=10 and size<=31 and (not w or size>=w+2):
        mass=q[:size]
        keys=sum(k in (0,1 if rev else 13) for k in mass)
        gain=keys+mass.count(None)*surge.key_cards(s.pool,rev)/sum(s.pool)
        if (not m and gain>.15 or not w and gain>=.5 and value<3540 and size>=13
            or w and m and n>=12 and value<3620 and gain>.8 and
            surge.key_cards(m.need,rev)==surge.key_cards(h,rev)>0):
            return 'Recover',m,diag
    if m:return label,m,diag
    return ('Pass' if w else 'Recover'),None,diag
