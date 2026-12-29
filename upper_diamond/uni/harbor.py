"""Evaluate lower registered backups with exactly the common move generator.

A four-card response can leave both a clear-field exit and an overcall followed
by an exit. The ordinary shortlist limits backups to very high numbers. Here
only the scoring of an already eligible opening response sees lower options.
"""
from upper_diamond.master_budget import check
from upper_diamond.move_safety import special_exposed
from .position import Choice

MODES={'pier':'strongest_backup','twin':'both_exits','sail':'keep_if_low',
       'ebb':'only_if_both','isle':'protect_top'}


def alternatives(s,choices):
    main,strong,ready,pin,save=choices
    b=s.book
    banks=[]
    top=strong.move.value
    for i,(m,left) in enumerate(b.options(s.h,4,s.x,remainder=True)):
        if i%16==0:check()
        if m.value>=top or special_exposed(m) or sum(left)<=4:continue
        seq=next(b.sets(left,4,m.value),None)
        if not seq or len(seq)==1:continue
        back=seq[0]
        free=bool(b.tail(left))
        banks.append(Choice('Pin',0.,m,back,free,True,quality=1.))
    def strongest(c):
        return c.backup.value,c.free,c.move.value
    def protected(c):
        return c.free,c.backup.value,c.move.value
    anchor=max(banks,key=strongest,default=save)
    both=max(banks,key=protected,default=save)
    keep=pin if pin.backup else save
    safe=both if both.backup and both.free else keep
    full=anchor if anchor.backup and anchor.backup.value==top else keep
    return anchor,both,keep,safe,full


def propose(s,choices,best,d,mode):
    options=alternatives(s,choices)
    idx=list(MODES).index(mode)
    reply=options[idx]
    return reply,dict(counterfactual='four',mode=mode,original='Refill',before_score=d['score'],
                      backup_below_million=bool(reply.backup and reply.backup.value<1000000),
                      free_and_backup=bool(reply.free and reply.backup),
                      response=MODES[mode],changed=True)
