"""Exact coefficients after paired warnings. See the second box in the oil article."""
from fractions import Fraction as F
from certificate import prior, R, joint, dot, require

# The four probabilities are affine functions of z by definition of the error model.
# Hence their intercept and slope identify them everywhere.
p0 = joint(1,1,F(0))
delta = [5*(a-b) for a,b in zip(joint(1,1,F(1,5)),p0)]
def pair(x):
    return dot(x,p0),dot(x,delta)
def at(coeff,z):
    return coeff[0]+coeff[1]*z
m=pair((1,1,1,1))
s=pair((1,1,0,0))
c=pair((0,1,0,1))
producers,airlines,_=map(pair,zip(*R))
require(m==(F('.124'),F('.18')))
require(s==(F('.098'),-F('.21')) and c==(F('.068'),-F('.06')))
require(producers==(F('.00472'),-F('.0396')))
require(airlines==(-F('.02536'),F('.114')))
require(at(airlines,F(1,5))<0 and airlines[1]>0)
cut=-producers[0]/producers[1]
require(cut==F(59,495))
print("Weighted return coefficients, producers and airlines:", producers,airlines)
print("Cash threshold after both warnings, without bonds:",cut)
for z in [F(1,25),F(7,50)]:
    post=[at(x,z)/at(m,z) for x in (s,c,producers,airlines)]
    print("Joint error rate",z,"shortfall, contraction and two conditional mean returns",*post)
    require(tuple(round(a*100) for a in post[:2])==((68,50) if z==F(1,25) else (46,40)))
