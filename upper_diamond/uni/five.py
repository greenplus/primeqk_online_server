"""Five-card reply decision."""


def registered(s,rows,primary,mode):
    """One response to a five-card opening, after actual draw if any."""
    from .position import Choice,high,faces
    from upper_diamond.master_budget import check
    from upper_diamond.move_safety import special_exposed
    from upper_diamond.tamago_moves import kkj_gap
    assert s.turn==1 and s.w==5 and not s.reverse
    options=[]
    b=s.book
    for i,(m,left) in enumerate(b.options(s.h,s.w,s.x,remainder=True)):
        if i%16==0:check()
        if special_exposed(m) and i:continue
        free=bool(b.tail(left))
        end=next(b.sets(left,s.w,m.value),None) if sum(left)>s.w else None
        back=end[0] if end and len(end)>1 and not special_exposed(m) else None
        basic=Choice('Block' if free else 'Contest',0.,m,free=free,quality=float(free))
        hold=Choice('Pin',0.,m,back,free,True,quality=1.) if back else None
        keep=(free,high(left),faces(left),-kkj_gap(left),m.value)
        options.append((basic,hold,keep))
    assert options and primary.move
    highcard=options[0][0]
    ready=next((a for a,_,_ in options if a.free),highcard)
    save=max(options,key=lambda t:t[2])[0]
    backups=[t[1] for t in options if t[1]]
    pin=max(backups,key=lambda c:(c.backup.value,c.free,c.move.value),default=save)
    both=max(backups,key=lambda c:(c.free,c.backup.value,c.move.value),default=ready)
    choices=dict(main=primary,high=highcard,ready=ready,pin=pin,both=both,save=save)
    return choices


def propose(s,rows,primary,best,d,mode):
    assert s.turn==1 and s.w==5 and best.kind=='Refill'
    key='reply'+str(s.w)
    choices=registered(s,rows,primary,mode)
    details=dict(mode=mode,original='Refill',before_score=d['score'])
    from . import atoll
    x=atoll.inputs(s,choices,d['score'])
    selected,info=atoll.evaluate(atoll.model('Sand50'),x)
    details.update(info)
    if not selected:
        return None,dict(screened=key,response='refill',**details)
    return choices[selected],dict(extension=key,response=selected,changed=True,**details)
