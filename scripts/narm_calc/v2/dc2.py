# Copied unchanged (apart from this line) from .scratch/narm_v2_calc/dc2.py (gitignored scratch), 2026-11-08, so the narm-prerun tag can pin it (plan s14 item 7).
import numpy as np
from scipy import stats
rng=np.random.default_rng(5)
def power(S,sd,infl,delta,true=0.0,M=60000):
    d=true+rng.normal(0,sd*infl,(M,S)); m=d.mean(1); se=d.std(1,ddof=1)/np.sqrt(S); c=stats.t.ppf(.975,S-1)
    return np.mean((m-c*se>-delta)&(m+c*se<delta))
def mind(S,sd,infl):
    lo,hi=0.01,0.4
    for _ in range(20):
        mid=(lo+hi)/2
        if power(S,sd,infl,mid,M=15000)>=.8: hi=mid
        else: lo=mid
    return hi
# per-seed sd of Delta_C (mean of 4 pairings) on s_pair scale: scenario A .0694, B .0729 (spair2.py); stress 0.100 (C1 ~1.4x noisier, as dc.py's .09/.065)
for S in (12,8):
    for lab,sd in (('A',.0694),('B',.0729),('stress',.100)):
        print(f'S={S} {lab} sd={sd}: SE(x1.2)={1.2*sd/np.sqrt(S):.4f}  power(true 0) delta_C=.06:{power(S,sd,1.2,.06):.2f} .08:{power(S,sd,1.2,.08):.2f} .10:{power(S,sd,1.2,.10):.2f} .12:{power(S,sd,1.2,.12):.2f}  min delta 80%: {mind(S,sd,1.2):.3f}; full CI width {2*stats.t.ppf(.975,S-1)*1.2*sd/np.sqrt(S):.3f}')
# directional power: true Delta_C = +0.106 (kappa scenario), sd .0643 (S=12) / 8
from scipy import stats as st
def pdir(S,sd,infl,true,M=60000):
    d=true+rng.normal(0,sd*infl,(M,S)); m=d.mean(1); se=d.std(1,ddof=1)/np.sqrt(S); c=st.t.ppf(.975,S-1)
    return np.mean(np.abs(m)>c*se)
print('directional power, true +0.106: S=12',round(pdir(12,.0643,1.2,.106),3),' S=8',round(pdir(8,.0643,1.2,.106),3),' true +0.05 S=12',round(pdir(12,.0643,1.2,.05),3))
