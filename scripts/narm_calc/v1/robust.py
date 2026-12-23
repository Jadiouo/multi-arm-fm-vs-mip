# Copied unchanged (apart from this line) from .scratch/narm_v1_calc/robust.py (gitignored scratch), 2026-11-08, so the narm-prerun tag can pin it (plan s14 item 7).
import numpy as np
from scipy import stats
import sys; sys.path.insert(0,__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
from power import cfgs, fe_weights
rng=np.random.default_rng(7)
cf=cfgs(11); n=len(cf); N=np.array([c[0] for c in cf]);K=np.array([c[1] for c in cf]);D=N*K
subsets={'all':list(range(n))}
for i in range(n): subsets[f'-{cf[i]}']=[j for j in range(n) if j!=i]
for d in (8,16,32): subsets[f'-D{d}']=[j for j in range(n) if D[j]!=d]
subsets['-k2']=[j for j in range(n) if K[j]!=2]; subsets['-(1,32)']=[j for j in range(n) if cf[j]!=(1,32)]; subsets['-N8']=[j for j in range(n) if N[j]!=8]
W={}
for nm,idx in subsets.items():
    w=fe_weights([cf[j] for j in idx])
    if w is None: print('unidentified',nm); continue
    full=np.zeros(n); full[idx]=w; W[nm]=full
print(len(W)-1,'deletion subsets; SE per unit (σ=1,S=1):',{k:round(float(np.sqrt((v**2).sum())),3) for k,v in W.items() if k in('all','-N8','-D8','-D16','-D32','-k2','-(1,32)')})
delta=0.04
def sim(S,sig,infl,true,M=20000):
    G=rng.normal(0,sig*infl,(M,S,n)); G=G+true*np.log(N)[None,None,:]   # theta true on ln N (within D)
    Gm=G.mean(1)                                   # config means [M,n]
    th_s=G@W['all']; m=th_s.mean(1); se=th_s.std(1,ddof=1)/np.sqrt(S); c=stats.t.ppf(.975,S-1)
    eq=(m-c*se>-delta)&(m+c*se<delta)
    sub_ok=np.ones(M,bool); sub_ci=np.ones(M,bool)
    for nm,w in W.items():
        if nm=='all': continue
        t=Gm@w; sub_ok&=(np.abs(t)<delta)
    # reviewer-style: every subset CI inside band (z=1.96 analytical SE)
        se_sub=np.sqrt((w**2).sum())*sig*infl/np.sqrt(S)
        sub_ci&=(np.abs(t)<delta-1.96*se_sub)
    return eq.mean(), (eq&sub_ok).mean(), (eq&sub_ci).mean()
for S in (8,12):
  for infl in (1.0,1.2):
    for true in (0.0,0.01,0.02):
        a,b,c=sim(S,0.065,infl,true)
        print(f'S={S} infl={infl} true θ={true}: P(equiv)={a:.3f}  P(equiv & all17 point-est inside ±δ)={b:.3f}  [reviewer-style all-CI: {c:.3f}]')
