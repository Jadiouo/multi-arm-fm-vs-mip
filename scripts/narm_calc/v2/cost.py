# Copied unchanged (apart from this line) from .scratch/narm_v2_calc/cost.py (gitignored scratch), 2026-11-08, so the narm-prerun tag can pin it (plan s14 item 7).
import numpy as np, itertools
TR={'FM':38.0,'MIP':56.0,'BC':41.0,'DD':37.0,'HT':40.0}   # train secs, 24000 steps, GPU (results/s1 ext_*/main_v3m_* secs_train means)
CK={2:.0046,4:.0052,8:.0059,16:.0068,32:.0110}              # secs per demo per arm (secs_demo/n_demos, results/s1)
WALL=0.5
def unit(N): return 0.45*N+0.06          # secs per 100 eval episodes (mujoco 0.3*N *1.5 latch + policy 0.06)
def probe(m,N): return (1.4*N+0.05) if m in('FM','DD','HT') else 0.03*N
def cell(m,N,k,n,mult=1.0,full=True):
    D=N*k
    units=(5+(6 if m in('FM',) else 0)) if full else 3
    return TR[m]*mult+units*unit(N)+probe(m,N)+(1+0.1*D)
def demo(N,k,n,full=True): return (n+(500 if full else 300))*N*CK[k]
def block(cfgs,methods,ns,seeds,mult=1.0,full=True,mults=None):
    tot=0;cells=0
    for (N,k) in cfgs:
        for n in ns:
            tot+=demo(N,k,n,full)*seeds       # one demo group per (cfg,n,seed), shared by the methods in the invocation
            for m in methods:
                tot+=cell(m,N,k,n,(mults or {}).get(m,mult),full)*seeds; cells+=seeds
    return cells,tot/3600.0
C11=[(1,8),(2,4),(4,2),(1,16),(2,8),(4,4),(8,2),(1,32),(2,16),(4,8),(8,4)]
C14=C11+[(1,2),(1,4),(2,2)]
C8=[c for c in C11 if c[0]*c[1]>=16]
C1R=[(2,8),(4,4),(2,16),(4,8)]
NS=[50,200,800,3200]
def S1runner(m,k,n,full=False): # old run_s1 N=1, E=300 single sigma
    return TR[m]+3*unit(1)+probe(m,1)+(1+0.1*k)
if __name__=='__main__':
    rows=[]
    def add(name,cells,hrs,tier): rows.append((name,cells,hrs,hrs*WALL,tier)); 
    # P0.5 (old runner, separate invocation per method -> demos per invocation)
    c=0;t=0
    for k in (2,8,32):
        for r in range(3):
            for m in ('FM','MIP'):
                for n in (200,800):
                    for s in range(3):
                        t+=S1runner(m,k,n)+(n+300)*CK[k]; c+=1
    add('P0.5',c,t/3600,'A')
    P1C0=[(1,8),(2,4),(4,4),(8,2),(1,32),(2,16),(8,4)]; P1C1=[(4,4)]
    c1,h1=block(P1C0+P1C1,['FM','MIP'],[200,800],3); add('P1 r1',c1,h1,'A')
    # tuning: S,M,L mult 1,1.1,2.6 x 2 act_norm ; lite
    TUNE=[(2,4),(4,4),(2,16),(8,4)]; c=0;h=0
    for mult in (1.0,1.1,2.6):
        for an in (0,1):
            cc,hh=block(TUNE,['FM','MIP'],[200,1600],3,mult=mult,full=False); c+=cc;h+=hh
    add('T tuning',c,h,'A')
    res={}
    for S in (12,8):
        for nm,cf in (('11',C11),('14',C14),('8',C8)):
            res[(S,nm)]=block(cf,['FM','MIP'],NS,S)
    c,h=res[(12,'11')]; add('M0 main C0 (11cfg,12 seeds)',c,h,'A')
    c,h=block(C1R,['FM','MIP'],NS,12); add('C1 reduced (4cfg,12 seeds)',c,h,'A')
    c,h=block([(2,4),(4,4),(8,4),(4,8)],['FM','MIP'],[200,800],4,mult=1.65*0+1.65); add('S1 capacity',c*2,h*2,'A')   # 2 variants
    c,h=block([(4,4),(2,4)],['FM','MIP'],[200,800],8); add('S2 null (NC1+NC2)',c*2,h*2,'A')
    c=0;h=0
    for m in ('BC','MIP','FM'):
        for k in (2,8):
            for n in (200,800):
                h+=(S1runner(m,k,n)+ (n+100)*CK[k])/3600; c+=1
    add('S3 repro (E=100)',c,h*0+h,'A')
    cb,hb=block(C8,['BC'],NS,4); add('BC descriptive',cb,hb,'B')
    cc,hc=block([(8,2),(8,4)],['FM','MIP'],NS,4); add('C1 N=8 desc',cc,hc,'B')
    c,h=block([(4,4),(1,8)],['FM','MIP'],[200,800],4); add('S4 sigma_train',c*2,h*2,'B')
    c,h=block([(2,4),(4,4),(8,2),(4,8),(4,4)],['DD','HT'],[200,800],4); add('S5 ring',c,h,'B')
    c,h=block([(1,8)],['FM','MIP'],[200,800],4); add('S4e pure-dim (exploratory)',c*2,h*2,'B')
    print(f"{'stage':36s}{'cells':>6s}{'cell-h':>8s}{'wall-h':>8s} tier")
    for r in rows: print(f'{r[0]:36s}{r[1]:6d}{r[2]:8.2f}{r[3]:8.2f} {r[4]}')
    for tier in 'AB':
        print(tier,sum(r[1] for r in rows if r[4]==tier),round(sum(r[2] for r in rows if r[4]==tier),2),round(sum(r[3] for r in rows if r[4]==tier),2))
    print('ALL',sum(r[1] for r in rows),round(sum(r[2] for r in rows),2),round(sum(r[3] for r in rows),2))
    print('\nM0 alternatives (FM+MIP, 4 n):')
    for k,v in res.items(): print(k,v[0],round(v[1],2),'cell-h',round(v[1]*WALL,2),'wall-h')
    # check against reviewer 28.1 h: 14cfg x 3 methods x 8 seeds
    c,h=block(C14,['BC','MIP','FM'],NS,8); print('draft-scope check 14cfg x3 meth x8 seeds:',c,round(h,1),'cell-h (reviewer 28.1)')
    # per-N breakdown for M0 11cfg 12 seeds
    for Nn in (1,2,4,8):
        c,h=block([x for x in C11 if x[0]==Nn],['FM','MIP'],NS,12); print('M0 N=%d'%Nn,c,round(h,2),'cell-h',round(h*WALL,2),'wall-h')
    c,h=block([(8,2),(8,4)],['FM','MIP'],NS,1); print('N=8 one seed', round(h*3600/ c,1),'s per cell avg')
