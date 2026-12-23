# Copied unchanged (apart from this line) from .scratch/narm_v1_calc/dc.py (gitignored scratch), 2026-11-08, so the narm-prerun tag can pin it (plan s14 item 7).
import numpy as np
from scipy import stats
rng=np.random.default_rng(3)
def power(S,sig,infl,delta,pairs=4,M=40000):
    # Delta_s = mean over pairs of (G_C1 - G_C0): each G has sd sig*infl, independent -> diff sd sqrt(2)*sig*infl
    d=rng.normal(0,np.sqrt(2)*sig*infl,(M,S,pairs)).mean(2)
    m=d.mean(1); se=d.std(1,ddof=1)/np.sqrt(S); c=stats.t.ppf(.975,S-1)
    return np.mean((m-c*se>-delta)&(m+c*se<delta))
for S in (12,8):
    for sig in (0.065,0.09):
        for delta in (0.05,0.06,0.08):
            print(f'S={S} σ_G={sig} δ_C={delta}: power {power(S,sig,1.2,delta):.3f}')
# min delta for 80%
for S in (12,8):
  for sig in (0.065,0.09):
    lo,hi=0.01,0.2
    for _ in range(20):
        mid=(lo+hi)/2
        if power(S,sig,1.2,mid,M=10000)>=.8: hi=mid
        else: lo=mid
    print('S',S,'sig',sig,'delta_C for 80%:',round(hi,3))
# P0.5 / pilot sigma upper bound
from scipy.stats import chi2
for df in (14,16):
    print('df',df,'upper80 factor sqrt(df/chi2_.2)=',round(np.sqrt(df/chi2.ppf(.2,df)),3))
