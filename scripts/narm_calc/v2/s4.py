# Copied unchanged (apart from this line) from .scratch/narm_v2_calc/s4.py (gitignored scratch), 2026-11-08, so the narm-prerun tag can pin it (plan s14 item 7).
import sys; sys.path.insert(0,'.')
import cost
from cost import *
F=1.12
def blk(cf,ms,ns,seeds,share,mult=1.0,full=True):
    tot=0
    for (N,k) in cf:
        for n in ns:
            reps = 1 if share else len(ms)
            tot+=demo(N,k,n,full)*seeds*reps
            for m in ms: tot+=cell(m,N,k,n,mult,full)*seeds
    return tot/3600
def tierA(share):
    # J2,J3a/b,J4,J5,J6 (+J7 S2 part); J1,S3 use old runner (unchanged)
    P1=blk([(1,8),(2,4),(4,4),(8,2),(1,32),(2,16),(8,4),(4,4)],['FM','MIP'],[200,800],3,share)
    TU=[(2,4),(4,4),(2,16),(8,4)]
    T=sum(blk(TU,['FM','MIP'],[200,1600],3,share,mult=m,full=False) for m in (1,1,1.1,1.1,2.6,2.6))   # 2 act_norm x {S,M,L} -> calls
    M0=blk(C11,['FM','MIP'],NS,12,share); C1=blk(C1R,['FM','MIP'],NS,12,share)
    S1=2*blk([(4,4),(2,16),(4,8),(8,4)],['FM','MIP'],[200,800],4,share,mult=1.65)
    S2=2*blk([(4,4),(2,4)],['FM','MIP'],[200,800],8,share)
    return dict(P1=P1,T=T,M0=M0,C1=C1,S1=S1,S2=S2)
a=tierA(True); b=tierA(False)
for k in a: print(k, round(a[k]*F*.5,2),'->',round(b[k]*F*.5,2),'wall h')
print('sum shared/unshared wall (excluding J1,S3):',round(sum(a.values())*F*.5,2),round(sum(b.values())*F*.5,2),' delta',round((sum(b.values())-sum(a.values()))*F*.5,2))
# per-N M0 jobs shared vs unshared
for Nn in (1,2,4,8):
    cf=[x for x in C11 if x[0]==Nn]
    print('M0 N=%d'%Nn, round(blk(cf,['FM','MIP'],NS,12,True)*F*.5,2), round(blk(cf,['FM','MIP'],NS,12,False)*F*.5,2), ' halves(shared):',round(blk(cf,['FM','MIP'],NS,6,True)*F*.5,2))
# demo share of M0
d=sum(demo(N,k,n)*12 for (N,k) in C11 for n in NS)/3600
print('M0 demo cell-h',round(d,2),'of',round(blk(C11,['FM','MIP'],NS,12,True),2))
# J4c, J4d at coeff .6
for Nn,sc in ((1,1),(2,1),(4,1),(8,1)):
    cf=[x for x in C11 if x[0]==Nn]; h=blk(cf,['FM','MIP'],NS,12,True)*F
    print('N=%d wall 0.5: %.2f  0.6: %.2f  S=16(0.5): %.2f'%(Nn,h*.5,h*.6,h*.5*16/12))
