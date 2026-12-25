"""Finite two-state experiments, computed with rational arithmetic.

State 0 is normal activity. State 1 is contraction. Each row of an
experiment lists probabilities of its messages conditional on that state.
Run with Python 3.10+ and no external dependencies.
"""
from fractions import Fraction as F
from itertools import product

P = F(1, 5)

def symmetric(a):
    """First message warning, second all-clear."""
    return ((1-a, a), (a, 1-a))

def joint(x, y):
    """Independent conditional on the state, x message varies slowest."""
    return tuple(tuple(a*b for a,b in product(rx,ry)) for rx,ry in zip(x,y))

def outcomes(p, report):
    assert len(report)==2 and len(report[0])==len(report[1])
    assert all(sum(row)==1 and min(row)>=0 for row in report)
    for a,b in zip(*report):
        mass=(1-p)*a+p*b
        if mass:
            yield mass,p*b/mass

def hinge(q,t):
    return max(q-t,F(0))

def gain(p,report,t):
    """Gross value divided by the increase in slope at a single cutoff t."""
    return sum(m*hinge(q,t) for m,q in outcomes(p,report))-hinge(p,t)

def effect(p,x,y,t):
    return gain(p,joint(x,y),t)-gain(p,x,t)-gain(p,y,t)

def support(p, report):
    q=[z for _,z in outcomes(p,report)]
    return min(q),max(q)

def intervals(p,x,y):
    return [support(p,x)]+[support(q,x) for _,q in outcomes(p,y)]

def tv(a):
    return sum(abs(x-y) for x,y in zip(*a))/2

def construction(p,x,y):
    """Find a high cutoff with positive interaction and a lower one with negative interaction."""
    assert 0<p<1 and tv(x)>0 and tv(y)>0
    assert min(min(row) for row in x+y)>0
    r=max(support(p,x)[1],support(p,y)[1])
    s=support(p,joint(x,y))[1]
    assert p<r<s<1
    high=(r+s)/2
    # C is affine between adjacent posterior values including the prior.
    # Take half the distance to the next knot, or half the distance to a zero.
    next_knot=min(q for z in (x,y,joint(x,y)) for _,q in outcomes(p,z) if q>p)
    a,b=effect(p,x,y,p),effect(p,x,y,next_knot)
    assert a<0
    right=next_knot if b<=0 else p+(next_knot-p)*(-a)/(b-a)
    low=(p+right)/2
    assert p<low<high and effect(p,x,y,low)<0<effect(p,x,y,high)
    return low,high

def menu(p,x,y):
    """Return conditional means (normal, contraction) for the nested example."""
    low,high=construction(p,x,y)
    k=2*high/low
    scale=1/(4*(k+1))
    stock=(scale*high,scale*(high-1))
    cash=(F(0),F(0))
    hedge=(stock[0]-scale*k*low,stock[1]+scale*k*(1-low))
    return (stock,cash,hedge),low,high

def value(p,acts,experiment):
    def best(q):
        return max((1-q)*a+q*b for a,b in acts)
    return sum(m*best(q) for m,q in outcomes(p,experiment))-best(p)

def interaction(p,acts,x,y):
    return value(p,acts,joint(x,y))-value(p,acts,x)-value(p,acts,y)

X=symmetric(F(3,4))
Y=symmetric(F(9,10))
if __name__=='__main__':
    print("Endpoints (alone, after warning, after all-clear):", intervals(P,X,Y))
    for t,slope in [(F(1,2),F(16,100)),(F(13,36),F(36,100))]:
        a,b,c=[slope*gain(P,z,t) for z in (X,Y,joint(X,Y))]
        print("Threshold",t,"X, Y, XY gains", a,b,c,"increment",c-b,"interaction",c-a-b)
        print("Upfront fees, € per million before X", round(10**6*a/(F('1.048')+a)),
              round(10**6*(c-b)/(F('1.048')+c)))
    print("Robust range of stronger accuracy:", F(156,179), "inclusive to",F(12,13),"exclusive")
    acts,lo,hi=menu(P,X,Y)
    print("Alternative construction (not the article's returns):",acts)
    print("Thresholds",lo,hi,"interactions",interaction(P,acts[:2],X,Y),interaction(P,acts,X,Y))
