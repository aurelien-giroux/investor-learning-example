"""Independent check of 'What Is an Oil Report Worth? A Worked Example'.
Run python independent_check.py from any directory. Requires Python 3.10+, NumPy and SciPy.
No article files or data imports. Percentages are represented as fractions.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, minimize_scalar, linprog
import json
R=np.array([[22,-14,-6],[-2,-38,15],[-2,18,-6],[-26,-6,15]],float)/100
P=np.array([.28,.07,.52,.13])
def K(x): return np.column_stack((x,1-np.array(x)))
def supply(a): return K([a,a,1-a,1-a])
def cycle(a): return K([1-a,a,1-a,a])
def pair(s,c): return (s[:,:,None]*c[:,None,:]).reshape(4,-1)
S,D,C=supply(.8),supply(.9),cycle(.8)
A=np.ones((4,1))
channels=[A,S,D,C,pair(S,C),pair(D,C)]
fees=np.array([0,8000,30000,5000,13000,35000])
names=['none','S80','S90','C80','S80+C80','S90+C80']
checks=0
worstgap=0
def opt(p,r):
    # Pairwise transfers of capital including cash. On each line the
    # derivative is decreasing. Stop with a global concavity certificate.
    global checks,worstgap
    U=np.column_stack((r,np.zeros(4)))
    w=np.zeros(U.shape[1]); w[-1]=1.
    cap=np.full(len(w),.6); cap[-1]=1
    for _ in range(5000):
        z=1+U@w
        g=(p/z)@U
        i=np.argmax(np.where(cap-w>1e-14,g,-np.inf))
        j=np.argmin(np.where(w>1e-14,g,np.inf))
        if g[i]-g[j]<1.e-11: break
        t=min(w[j],cap[i]-w[i]); v=U[:,i]-U[:,j]
        def f(t):return (p/(z+v*t))@v
        if f(t)<0:t=brentq(f,0,t,xtol=1.e-14)
        w[i]+=t; w[j]-=t
    else: raise ArithmeticError((p,r,w))
    a=1.; b=-g@w
    for h in np.argsort(-g):
        b+=min(a,cap[h])*g[h];a-=min(a,cap[h])
    assert b<1.01e-11 and min(w)>-1e-12 and max(w-cap)<1e-12 and abs(w.sum()-1)<1e-11
    checks+=1;worstgap=max(worstgap,b)
    return p@np.log(z),w[:-1]
def value(k,r=R,p=P):
    return sum(m*opt(p*l/m,r)[0] for l,m in zip(k.T,p@k) if m>0)
def inc(r=R,p=P,a=.8,s=S):
    return -992000*np.expm1(value(s,r,p)-value(pair(s,cycle(a)),r,p))
def menu(r,p=P):
    return (1e6-fees)*np.exp([value(k,r,p) for k in channels])
out={}
for d in (2,3):
    r=R[:,:d];ce=menu(r);alt=max(ce[[0,2,3,5]])
    q={'ce':dict(zip(names,ce)),'fee_S80_against_alternatives':max(1e6-fees[i]+8000-alt*(1e6-fees[i])/ce[i] for i in [1,4]),
       'ceiling_C80':inc(r),'accuracy_at_5000':brentq(lambda a:inc(r,a=a)-5000,.7,.95),
       'by_supply_result':{},'prior_weights':opt(P,r)[1].tolist()}
    for label,l in zip(['warning','clear'],S.T):
        p=P*l/(P@l); base,w=opt(p,r)
        q['by_supply_result'][label]={'value':-992000*np.expm1(base-value(C,r,p)),'weights':w.tolist(),
           'after_C':[opt(p*c/(p@c),r)[1].tolist() for c in C.T],
           'accuracy_at_5000':brentq(lambda a:-992000*np.expm1(base-value(cycle(a),r,p))-5000,.6,.999)}
    out[str(d)]=q
assert abs(out['2']['ceiling_C80'])<1e-6 and abs(out['3']['ceiling_C80']-8099.8742)<.01
# Earliest positive increment for the bond fund, at either supply message.
# For each supply corner, the KKT inequalities are linear in signal reliability.
for d in (2,3):
    r=R[:,:d];roots=[]
    for l in S.T:
        p=P*l/(P@l);w=opt(p,r)[1]
        for j in range(2):
            def margins(a):
                gr=(p*cycle(a)[:,j]/(1+r@w))@r
                return np.where(w>.59,gr,-gr)
            m0,m1=margins(.5),margins(1)
            roots.extend((.5+.5*m0[i]/(m0[i]-m1[i])) for i in range(d) if m1[i]<0)
    out[str(d)]['zero_value_until']=min(roots)
def pr(q):return np.array([.35*(1-q),.35*q,.65*(1-q),.65*q])
def entry(q):
    p=pr(q); m=[]
    for l in np.column_stack((A,S)).T:
        z=p*l/(p@l); w=opt(z,R[:,:2])[1]
        gr=(z/(1+R[:,:2]@w))@R
        m.append(gr[2]-(0 if w.sum()<.999999 else min(gr[w>1e-7])))
    return max(m)
def gain(x):
    r=R.copy();r[1::2,2]=x;return inc(r)
out['boundaries']={'q_price':brentq(lambda q:inc(p=pr(q))-5000,.15,.2),'q_entry':brentq(entry,.24,.28),'gain_price':brentq(lambda g:gain(g)-5000,.10,.15)}
# False alarm allocation. As a function of its share t, the optimal gross log
# value is a supremum of affine functions. An optimal fixed policy gives
# a global affine lower bound, including between sampled points.
def fa(t):return K([.8,.8,.25*(1-t),t])
r=R[:,:2];h0=value(A,r)
def ceiling(t):return -1e6*np.expm1(h0-value(fa(t),r))
t=minimize_scalar(ceiling,bounds=(0,1),method='bounded',options={'xatol':1e-12}).x
weights=[opt(P*l/(P@l),r)[1] for l in fa(t).T]
def fixed(y):return sum((P*l)@np.log1p(r@w) for l,w in zip(fa(y).T,weights))
out['false_alarms']={'share':t,'minimum':ceiling(t),'fixed_policy_lower_bound':-1e6*np.expm1(h0-min(fixed(0),fixed(1))),'maximum':max(ceiling(0),ceiling(1))}
assert out['false_alarms']['fixed_policy_lower_bound']>36600
# An immediate C report may still be used with later public information.
# Under the paper's assumptions the best delayed C trade also dominates
# immediate trading with C when its CE is greater. Early jumps are independent of C.
for phi in (.5,1.):
    N=NC=0.; jumps=np.zeros(2)
    for l in supply(1).T:
        m=P@l;p=P*l/m;mean=p@r
        j=(1+mean)/(1+mean-phi*(mean-P@r))
        u=(1+r)/j-1;jumps+=m*(j-1)
        N+=m*value(A,u,p);NC+=m*value(C,u,p)
    # Both orders made before either signal. Also check a flexible
    # continuation when C is seen before deciding whether to order S.
    assert max(jumps)<1e-12
    msg=[]
    for c in C.T:
        p=P*c/(P@c)
        n=0.
        for l in supply(1).T:
            m=P@l;f=P*l/m;mean=f@r;j=(1+mean)/(1+mean-phi*(mean-P@r))
            n+=(p@l)*value(A,(1+r)/j-1,p*l/(p@l))
        msg.append({'C_now':995000*np.exp(value(A,r,p)),
          'C_wait':995000*np.exp((value(A,r,p)+n)/2),
          'C_order_S_wait':987000*np.exp((value(S,r,p)+n)/2)})
    adaptive=np.exp((P@C)@np.log([max(i.values()) for i in msg]))
    out['timing_phi_'+str(phi)]={'C_then_optional_S':adaptive,'by_immediate_C_message':msg,'none_wait':1e6*np.exp((value(A,r)+N)/2),'S90_wait_if_same_delay':970000*np.exp((value(D,r)+N)/2),'S90_C_wait_if_same_delay':965000*np.exp((value(pair(D,C),r)+NC)/2),'S_wait':992000*np.exp((value(S,r)+N)/2),
     'C_now':995000*np.exp(value(C,r)),'C_wait':995000*np.exp((value(C,r)+NC)/2),
     'both_wait':987000*np.exp((value(pair(S,C),r)+NC)/2)}
# Stress test the full simultaneous menu in the same draws as recompute.py.
# The separate LP checks if a feasible fully invested portfolio beats cash
# in *all* four rows. Borrowing and shorting remain prohibited.
rng=np.random.default_rng(20261223)
for scale in (.01,.02):
    rows=[]
    for h in range(200):
        r=R+rng.uniform(-scale,scale,R.shape)
        a,b=menu(r[:,:2]),menu(r)
        unheld=all(opt(P*l/(P@l),r)[1][-1]<1e-7 for l in np.column_stack((A,S)).T)
        clear=all(opt(P*l/(P@l),r)[1][-1]<1e-7 for l in pair(S,C)[:,1::2].T)
        warn=all(opt(P*l/(P@l),r)[1][-1]>1e-7 for l in pair(S,C)[:,::2].T)
        x=linprog([0,0,0,-1],A_ub=np.c_[-r,np.ones(4)],b_ub=np.zeros(4),
            A_eq=[[1,1,1,0]],b_eq=[1],bounds=[(0,.6)]*3+[(None,None)])
        assert x.success
        rows.append([unheld,clear,warn,a.argmax()==1,b.argmax()==4,-x.fun>1e-8,inc(r),inc(r[:,:2]),b[4]-max(np.delete(b,4))])
    U,L,W,F,G,H,I,J,T=np.array(rows).T
    out[str(scale)]={'draws':len(U),'unheld':int(U.sum()),'clear_no_bonds':int(L.sum()),'warnings_bonds':int(W.sum()),
      'best_S_without':int(F.sum()),'best_SC_with':int(G.sum()),'all_five':int((U*L*W*F*G).sum()),
      'surely_beats_cash':int(H.sum()),'all_five_excl_sure':int((U*L*W*F*G*(1-H)).sum()),
      'min_C_value':I.min(),'max_C_value_without':J.max(),'min_menu_advantage_with':T.min()}
# Structured counterexample: common factor change in the bond's returns.
def shift(x):
    r=R.copy();r[:,2]+=x;return r
out['parallel_shift']={'price_crossing':brentq(lambda x:inc(shift(x))-5000,-.025,0),
 'cases':{str(x):{'ceiling':inc(shift(x)),'best':names[menu(shift(x)).argmax()]} for x in [-.02,-.015,-.01,0]}}
out['optimisations']=checks;out['largest_concavity_gap']=worstgap
report=json.dumps(out,indent=2,allow_nan=False)
Path(__file__).with_name('independent_check.json').write_text(report+'\n')
print(report)
