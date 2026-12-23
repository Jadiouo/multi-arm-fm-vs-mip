# Copied unchanged (apart from this line) from .scratch/narm_v1_calc/power.py (gitignored scratch), 2026-11-08, so the narm-prerun tag can pin it (plan s14 item 7).
import numpy as np, itertools
from scipy import stats
rng=np.random.default_rng(20261108)
def cfgs(kind):
    if kind==14: D=[2,4,8,16,32]; return [(1,2),(1,4),(2,2),(1,8),(2,4),(4,2),(1,16),(2,8),(4,4),(8,2),(1,32),(2,16),(4,8),(8,4)]
    if kind==11: return [(1,8),(2,4),(4,2),(1,16),(2,8),(4,4),(8,2),(1,32),(2,16),(4,8),(8,4)]
    if kind==8: return [(1,16),(2,8),(4,4),(8,2),(1,32),(2,16),(4,8),(8,4)]
def fe_weights(cf):
    N=np.array([c[0] for c in cf]);K=np.array([c[1] for c in cf]);D=N*K
    Ds=sorted(set(D)); X=np.column_stack([np.log(N)]+[(D==d).astype(float) for d in Ds])
    if np.linalg.matrix_rank(X)<X.shape[1]: return None
    A=np.linalg.pinv(X.T@X)@X.T
    return A[0]    # theta weights on config vector
def unit_se(cf):
    w=fe_weights(cf); return np.sqrt((w**2).sum())
if __name__=='__main__':
    for kind in (14,11,8):
        cf=cfgs(kind); u=unit_se(cf)
        print(kind,'configs: SE per unit sigma_G per sqrt(seed) =',round(u,4),' SE(σ=.065,S=8)=',round(u*.065/np.sqrt(8),4),' S=12:',round(u*.065/np.sqrt(12),4))
    # t-procedure power by simulation
    delta=0.04
    def power_sim(cf,S,sig,infl=1.0,true=0.0,M=20000):
        w=fe_weights(cf); n=len(cf)
        G=rng.normal(0,sig*infl,(M,S,n))   # seed-level config noise (inflation applied to noise)
        th=G@w+true                       # theta_s
        m=th.mean(1); s=th.std(1,ddof=1); se=s/np.sqrt(S); c=stats.t.ppf(.975,S-1)
        return np.mean((m-c*se>-delta)&(m+c*se<delta))
    for kind in (14,11,8):
        cf=cfgs(kind)
        for S in (8,12):
            res={}
            for infl in (1.0,1.2):
                # find sigma_max with 80% power
                lo,hi=0.02,0.2
                for _ in range(22):
                    mid=(lo+hi)/2
                    if power_sim(cf,S,mid,infl,M=6000)>=0.8: lo=mid
                    else: hi=mid
                res[infl]=round(lo,4)
            print(f'{kind} cfg S={S}: sigma_max(80% power, t-CI by seed-level theta_s) infl1.0={res[1.0]} infl1.2={res[1.2]};  power at σ=.065: ', [round(power_sim(cf,S,.065,i,M=40000),3) for i in (1.0,1.2)], ' at σ=.0564:',[round(power_sim(cf,S,.0564,i,M=40000),3) for i in (1.0,1.2)], ' at σ=.077:',[round(power_sim(cf,S,.077,i,M=40000),3) for i in (1.0,1.2)])
