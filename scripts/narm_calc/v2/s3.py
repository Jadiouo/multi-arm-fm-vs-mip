# Copied unchanged (apart from this line) from .scratch/narm_v2_calc/s3.py (gitignored scratch), 2026-11-08, so the narm-prerun tag can pin it (plan s14 item 7).
import numpy as np, sys
from scipy import stats
sys.path.insert(0,'.')
from power import cfgs, fe_weights
from scipy.stats import chi2
rng=np.random.default_rng(11)
cf=cfgs(11); w=fe_weights(cf); N=np.array([c[0] for c in cf]); u=np.sqrt((w**2).sum())
print('configs',cf); print('theta weights',np.round(w,3)); print('unit SE',round(u,4))
W={n:float((w[N==n]**2).sum()/u**2) for n in (1,2,4,8)}; print('variance share W_N',{k:round(v,3) for k,v in W.items()})
def P(S,sig,mult,infl=1.2,true=0.0,delta=.04,M=60000):
    sd=sig*np.where(np.isin(N,mult[0]),mult[1],1.0)
    G=rng.normal(0,1,(M,S,len(cf)))*sd*infl; th=G@w+true
    m=th.mean(1); se=th.std(1,ddof=1)/np.sqrt(S); c=stats.t.ppf(.975,S-1)
    return np.mean((m-c*se>-delta)&(m+c*se<delta))
for lab,mult in (('all 1.0',([8],1.0)),('N=8 x1.5',([8],1.5)),('N>=4 x1.5',([4,8],1.5)),('N=8 x2.0',([8],2.0))):
    print(lab,'S=12 infl1.2:',round(P(12,.065,mult),3),' infl1.0:',round(P(12,.065,mult,infl=1.0),3),' S=16 infl1.2:',round(P(16,.065,mult),3))
# equivalent N=8 multiplier that exhausts 1.2: SE ratio for N=8 x m = sqrt(1-W8+W8 m^2)
for m in (1.5,2.0): print('SE ratio N=8 x',m, round(np.sqrt(1-W[8]+W[8]*m*m),3), ' N>=4 x1.5:', round(np.sqrt(W[1]+W[2]+(W[4]+W[8])*2.25),3))
# K3 plug-in: pilot has configs (1,8),(2,4),(4,4),(8,2),(1,32),(2,16),(8,4); each 3 seeds, 2-n-avg diff -> df=2 per config
dfN={1:4,2:4,4:2,8:4}   # pooled within N: configs per N * 2
a={n:W[n] for n in W}
sat=lambda: (sum(a.values()))**2/sum(a[n]**2/dfN[n] for n in a)
dfe=sat(); print('Satterthwaite df_eff (equal sigma_N):',round(dfe,2))
f=np.sqrt(dfe/chi2.ppf(.2,dfe)); print('80% upper factor',round(f,3))
# pooled-v1 comparison: df=14 -> 1.216
sm={8:.0598,12:.0778,16:.0922}
for S,v in sm.items(): print('S',S,'sigma_max',v,' pilot-unit threshold on sigma_eff (0.86*f):',round(v/(.86*f),4),' v1 (0.86*1.216 =1.046):',round(v/1.046,4))
print('--- S=8 rows')
for lab,mult in (('N=8 x1.5',([8],1.5)),('N>=4 x1.5',([4,8],1.5))):
    print(lab,'S=8 infl1.2:',round(P(8,.065,mult),3))
