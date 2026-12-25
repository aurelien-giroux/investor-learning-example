"""Reproduce the comparison of the two oil forecasts with fixed individual error rates."""
from itertools import product
import numpy as np
from recompute import (SUPPLY_STATE, DEMAND_STATE, RETURNS, with_bond, growth_n,
                       binary_channel, combine_independent, price_ceiling)
S = binary_channel(SUPPLY_STATE, .8, .8)
C = binary_channel(DEMAND_STATE, .8, .8)

def joint(z):
    """Probability z of both errors in each state, with 20% individual error rates."""
    if not 0 <= z <= .2:
        raise ValueError('Joint error probability must be between 0 and 0.2')
    m = np.column_stack([np.choose((SUPPLY_STATE != s).astype(int) +
                                   (DEMAND_STATE != c).astype(int),
                                   [.6+z, .2-z, z])
                         for s,c in product([True,False], repeat=2)])
    a = m.reshape(4,2,2)
    assert np.allclose(a.sum(axis=2), S) and np.allclose(a.sum(axis=1), C)
    return m

def main():
    assert np.allclose(joint(.04), combine_independent(S,C))
    records = []
    for r in (RETURNS, with_bond()):
        g = lambda m: growth_n(m,r)[0]
        u,s,c = map(g, [np.ones((4,1)), S,C])
        a = g(joint(.04))
        records.append(np.array([u,s,c,a]))
        print('Risky assets',r.shape[1], 'gross log returns (none, supply, contraction, both)', u,s,c,a)
        print('Interaction under conditional independence', (a-s)-(c-u))
        assert a-s < c-u
        curve = [g(joint(i/100)) for i in range(21)]
        assert min(np.diff(curve,n=2)) >= -1e-9
        for i in [0,4,14,20]:
            fee = price_ceiling(s,curve[i],992000)
            print('Joint errors', i/100, 'increment',curve[i]-s,'ceiling',round(fee,4))
            if i in (4,14):
                assert round(fee) == {(2,4):0,(2,14):5537,(3,4):8100,(3,14):13321}[r.shape[1],i]
    d = records[1]-records[0]
    assert max(abs(d[:2]))<1e-9 and d[3]>0
    print('Gains from access to bonds, same order', d)

if __name__ == '__main__':
    main()
