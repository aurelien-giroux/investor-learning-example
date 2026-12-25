"""Exact finite proof certificates for the constructed oil example. Python 3.10+.

No floating-point calculations, optimiser, empirical sample or tolerance.
Components are producers, airlines, bonds. Unallocated capital earns zero.
"""
from fractions import Fraction as Q
from itertools import product
from math import lcm, prod

def require(condition):
    if not condition:
        raise ArithmeticError('certificate failed')

prior = [Q(n,100) for n in (28,7,52,13)]
R = [tuple(Q(v,100) for v in row) for row in
     [(22,-14,-6),(-2,-38,15),(-2,18,-6),(-26,-6,15)]]
events = [(1,0),(1,1),(0,0),(0,1)]  # shortfall and contraction
cap,rest = Q(3,5),Q(2,5)
zero = (0,0,0)
def dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def vertices(n):
    # At most one coordinate can be strictly between the bounds at a vertex.
    return [w+(0,)*(3-n) for w in product((0,rest,cap),repeat=n)
            if sum(w)<=1 and (rest not in w or sum(w)==1)]

def price(w,i):
    return 1+dot(w,R[i])

def grad(m,w):
    return tuple(sum(m[i]*R[i][j]/price(w,i) for i in range(4)) for j in range(3))

def certify(m,w,n):
    # Unnormalised posterior weights merely multiply gradients by a positive constant.
    V=vertices(n)
    require(w in V and sum(m)>0)
    g=grad(m,w)
    gap=min(dot(g,w)-dot(g,v) for v in V if v!=w)
    require(gap>0)
    return gap

def basket(s,bond=False):
    a=rest if bond else cap
    return (a*s,a*(1-s),cap if bond else 0)

def likelihood(e,a=Q(4,5)):
    return a if e else 1-a

def marginal(s,a=Q(4,5)):
    return [p*likelihood(i==s,a) for p,(i,j) in zip(prior,events)]

def joint(s,c,z):
    return [p*([Q(3,5)+z,Q(1,5)-z,z][int(i!=s)+int(j!=c)])
            for p,(i,j) in zip(prior,events)]

def geometric(rows):
    # Product equals exp(N * sum m log(r)), evaluated with integer powers.
    require(sum(m for m,r in rows)==1 and all(r>0 and m>=0 for m,r in rows))
    N=lcm(*(m.denominator for m,r in rows))
    return prod(r**int(m*N) for m,r in rows),N

def check_ceiling(rows,rounded):
    factor,N=geometric(rows)
    def covers(fee):
        return factor*(1-fee/992000)**N>1
    require(covers(Q(rounded)-Q(1,2)) and not covers(Q(rounded)+Q(1,2)))
    require(covers(Q(5000)))
    require(factor < Q(100,99)**N) # extra log gain strictly below -log(.99)
    print('Ceiling in [euro - 0.5, euro + 0.5] about',rounded,'and above 5000. N =',N)

def main():
    for n in (2,3):
        require(len(vertices(n))==(5 if n==2 else 10))
        require(all(price(v,i)>0 for i in range(4) for v in vertices(n)))
    # Locate the exact prior optimum on the edge w=(x,1-x,0).
    l,h=Q(5155,10000),Q(5165,10000)
    left,right=(l,1-l,0),(h,1-h,0)
    a,b=grad(prior,left),grad(prior,right)
    require(a[0]>a[1] and b[0]<b[1])
    terms=[[tuple(prior[i]*v/price(w,i) for w in (left,right))
            for i,v in enumerate(col)] for col in zip(*R)]
    lo,hi=([sum(op(t) for t in col) for col in terms] for op in (min,max))
    require(min(lo[:2])>max(0,hi[2]))
    print('Prior optimum has producer weight strictly between',l,'and',h,'and no bonds.')
    for s,a,n in product((0,1),(Q(4,5),Q(9,10)),(2,3)):
        certify(marginal(s,a),basket(s),n)
    for z,n in [(Q(1,25),2),(Q(1,25),3),(Q(7,50),2)]:
        rows=[]
        for s,c in product((1,0),repeat=2):
            m=joint(s,c,z)
            require(all(m[i]+joint(s,1-c,z)[i]==marginal(s)[i] for i in range(4)))
            require(all(m[i]+joint(1-s,c,z)[i]==prior[i]*likelihood(j==c)
                        for i,(_,j) in enumerate(events)))
            if z==Q(1,25):
                require(all(m[i]==marginal(s)[i]*likelihood(j==c) for i,(_,j) in enumerate(events)))
            w=zero if z==Q(7,50) and c else basket(s,n==3 and c)
            gap=certify(m,w,n)
            print('z',z,'assets',n,'answers',s,c,'strict derivative gap',gap)
            rows.extend((mass,price(w,i)/price(basket(s),i)) for i,mass in enumerate(m))
        if z==Q(1,25) and n==2:
            require(all(r==1 for mass,r in rows))
            print('Increment is identically zero.')
        else:
            check_ceiling(rows,8100 if n==3 else 5537)
    # With no evidence, Jensen gives expected log return <= log(1.02).
    require(max(dot(prior,col) for col in zip(*R))==Q(1,50))
    # A feasible contraction-only rule suffices for a strict lower bound.
    rows=[(prior[i]*likelihood(c==j),price(zero if c else (Q(1,2),Q(1,2),0),i))
          for i,(_,j) in enumerate(events) for c in (0,1)]
    f,N=geometric(rows)
    require(f>Q(102,99)**N)
    print('Standalone gain > -log(.99) > incremental gain for both original mandates at independence.')
    print('All exact inequalities verified.')

if __name__=='__main__':
    main()
