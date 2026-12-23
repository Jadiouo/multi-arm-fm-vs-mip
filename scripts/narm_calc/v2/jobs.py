# Copied unchanged (apart from this line) from .scratch/narm_v2_calc/jobs.py (gitignored scratch), 2026-11-08, so the narm-prerun tag can pin it (plan s14 item 7).
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from cost import *
F=1.12
def W(h): return h*WALL*F
J=[]  # (job, stage, cells, cellh_adj, wall, tier)
def addj(name,stage,c,h,tier): J.append((name,stage,c,h*F,h*F*WALL,tier))
# P0.5
c=0;t=0
for k in (2,8,32):
    for r in range(3):
        for m in ('FM','MIP'):
            for n in (200,800):
                for s in range(3): t+=S1runner(m,k,n)+(n+300)*CK[k]; c+=1
addj('J1','P0.5 rho0 dose pilot',c,t/3600,'A')
P1C0=[(1,8),(2,4),(4,4),(8,2),(1,32),(2,16),(8,4)]; P1C1=[(4,4)]
c,h=block(P1C0+P1C1,['FM','MIP'],[200,800],3); addj('J2','P1 pilot r1',c,h,'A')
TUNE=[(2,4),(4,4),(2,16),(8,4)]
c1=h1=c2=h2=0
for mult in (1.0,1.1):
    for an in (0,1):
        cc,hh=block(TUNE,['FM','MIP'],[200,1600],3,mult=mult,full=False); c1+=cc;h1+=hh
for an in (0,1):
    cc,hh=block(TUNE,['FM','MIP'],[200,1600],3,mult=2.6,full=False); c2+=cc;h2+=hh
addj('J3a','T tuning S/M cap',c1,h1,'A'); addj('J3b','T tuning L cap',c2,h2,'A')
for Nn,j in ((1,'J4a'),(2,'J4b'),(4,'J4c'),(8,'J4d')):
    c,h=block([x for x in C11 if x[0]==Nn],['FM','MIP'],NS,12); addj(j,'M0 main C0 N=%d'%Nn,c,h,'A')
c,h=block([(2,8),(4,4)],['FM','MIP'],NS,12); addj('J5a','C1 D=16',c,h,'A')
c,h=block([(2,16),(4,8)],['FM','MIP'],NS,12); addj('J5b','C1 D=32',c,h,'A')
c,h=block([(4,4),(2,16),(4,8),(8,4)],['FM','MIP'],[200,800],4,mult=1.65); addj('J6','S1 capacity (2 variants)',c*2,h*2,'A')
c,h=block([(4,4),(2,4)],['FM','MIP'],[200,800],8); c*=2;h*=2
c3=0;h3=0
for m in ('BC','MIP','FM'):
    for k in (2,8):
        for n in (200,800): h3+=(S1runner(m,k,n)+(n+100)*CK[k])/3600; c3+=1
addj('J7','S2 null + S3 repro',c+c3,h+h3,'A')
cb,hb=block(C8,['BC'],NS,4); addj('J8','BC descriptive',cb,hb,'B')
cc,hc=block([(8,2),(8,4)],['FM','MIP'],NS,4); addj('J9','C1 N=8 desc',cc,hc,'B')
c,h=block([(4,4),(1,8)],['FM','MIP'],[200,800],4); c4,h4=c*2,h*2
c,h=block([(2,4),(4,4),(8,2),(4,8),(4,4)],['DD','HT'],[200,800],4)
addj('J10','S4 sigma_train + S5 ring',c4+c,h4+h,'B')
c,h=block([(1,8)],['FM','MIP'],[200,800],4); addj('J11','S4e pure-dim (exploratory)',c*2,h*2,'B')
print('job stage cells cellh wallh tier')
for j in J: print(f'{j[0]:5s}{j[1]:30s}{j[2]:6d}{j[3]:8.2f}{j[4]:7.2f} {j[5]}')
for t in 'AB':
    print(t,sum(j[2] for j in J if j[5]==t),round(sum(j[3] for j in J if j[5]==t),1),round(sum(j[4] for j in J if j[5]==t),1))
print('ALL',sum(j[2] for j in J),round(sum(j[3] for j in J),1),round(sum(j[4] for j in J),1))
print('max job wall',max(j[4] for j in J))
# scope options
fixed=[j for j in J if j[0] in('J1','J2','J3a','J3b','J6','J7')]
fixed_w=sum(j[4] for j in fixed); fixed_c=sum(j[2] for j in fixed)
print('fixed Tier A (P0.5,P1,T,S1,S2,S3):',fixed_c,round(fixed_w,2))
print('scope  seeds  M0cells M0wall  C1cells C1wall  TierAcells TierAwall  TierB(+BC adj) ')
for nm,cf in (('14',C14),('11',C11),('8',C8)):
    for S in (12,8):
        cm,hm=block(cf,['FM','MIP'],NS,S); cc,hc=block(C1R,['FM','MIP'],NS,S)
        print(nm,S,cm,round(W(hm),1),cc,round(W(hc),1),fixed_c+cm+cc,round(fixed_w+W(hm)+W(hc),1))
# 8 seeds, 11cfg: per-N job
for Nn in (1,2,4,8):
    c,h=block([x for x in C11 if x[0]==Nn],['FM','MIP'],NS,8); print('M0 S=8 N=%d'%Nn,c,round(W(h),2))
print('BC on 8cfg wall',round(W(hb),2))
# 14cfg extras cells: configs (1,2),(1,4),(2,2) wall
c,h=block([(1,2),(1,4),(2,2)],['FM','MIP'],NS,12); print('extra 3 cfg S=12',c,round(W(h),2))
# 12-seed: increment 8->12 for M0+C1
# spare rounds
c=0;t=0
for k in (2,8,32):
    for r in range(2):
        for m in ('FM','MIP'):
            for n in (200,800):
                for s in range(3): t+=S1runner(m,k,n)+(n+300)*CK[k]; c+=1
print('P0.5 round2 (2 mid doses)',c,round(t/3600*F,2),'cellh',round(t/3600*F*WALL,2),'wallh')
c,h=block(P1C0+P1C1,['FM','MIP'],[200,800],3); print('P1 r2',c,round(h*F*WALL,2))
c,h=block(C11,['FM','MIP'],NS,1); print('M0 11cfg per seed',c,round(h*F*WALL,2),'wall-h per seed;  C1 per seed', round(block(C1R,['FM','MIP'],NS,1)[1]*F*WALL,2))
print('avg s per cell M0:', round(block(C11,['FM','MIP'],NS,12)[1]*3600*F/1056,1))
