"""A binary decision between the reserved reply and Coral18's existing refill.

All probabilities here are fitted from prior training games, never the real
opponent's hand. The inputs are precisely those of the candidate ranker.
"""
import numpy as np
from . import lagoon


def combine(spec,pred):
    scores=[]
    types=None
    if 'gains' in spec:
        scores.append(pred['gains'])
    if 'risks' in spec:
        p=np.stack([pred['type'+str(i)] for i in range(4)],axis=-1).clip(.002,1.)
        types=p/p.sum(axis=-1,keepdims=True)
        scores.append(types@np.asarray(spec['values']))
    if 'nets' in spec:scores.append(pred['ranks'])
    score=np.stack(scores,axis=-1)@np.asarray(spec['weights'])
    return score,types


def infer(spec,x,nets):
    if 'advantage' in spec:
        from . import strait
        return strait.infer(spec,x,nets)
    row=lagoon.expand(x)[0,3]
    pred={}
    if 'gains' in spec:pred['gains']=lagoon.tree_value(spec['gains'],row)
    if 'risks' in spec:
        for i,model in enumerate(spec['risks']):
            pred['type'+str(i)]=lagoon.tree_value(model,row)
    if nets:
        pred['ranks']=np.mean([lagoon.output(m,lagoon.accumulators(m,x)[3]) for m in nets])
    result,types=combine(spec,pred)
    value=float(result)
    details=dict(best_reply='pin',value=round(value,5),threshold=spec['margin'])
    if types is not None:
        details['estimated_exit']=round(float(types[2]+types[3]),5)
        details['estimated_counter']=round(float(types[1]+types[3]),5)
    return (3 if value>spec['margin'] else None),details
