# Copied unchanged (apart from this line) from .scratch/narm_v2_calc/spair2.py (gitignored scratch), 2026-11-08, so the narm-prerun tag can pin it (plan s14 item 7).
import numpy as np
from scipy import stats
rng=np.random.default_rng(20261109)
E=300; W4=np.array([.5,1,1,.5])/3.0
FMp=np.array([.85,.92,.96,.97]); MIPp=np.array([.68,.78,.84,.86])
lg=lambda p:np.log(p/(1-p)); sg=lambda x:1/(1+np.exp(-x))
def cell(N,p,kappa,coupled,z,tau_k,rho,chunk=500):
    reps=len(z); oa=[];op=[]
    for st in range(0,reps,chunk):
        zz=z[st:st+chunk]; r=len(zz); pp=sg(zz)
        if rho>0:
            z0=rng.standard_normal((r,E,1)); zi=rng.standard_normal((r,E,N))
            u=np.sqrt(rho)*z0+np.sqrt(1-rho)*zi; arms=u<stats.norm.ppf(pp)[:,None,None]
        else: arms=rng.random((r,E,N))<pp[:,None,None]
        if coupled:
            kk=sg(lg(kappa)+tau_k*rng.standard_normal(r)); same=rng.random((r,E,max(N-1,1)))<kk[:,None,None]
        else: same=np.ones((r,E,max(N-1,1)),bool)
        pair=arms[:,:,:-1]&arms[:,:,1:]&same[:,:,:N-1]
        oa.append(arms.mean((1,2))); op.append(pair.mean((1,2)))
    return np.concatenate(oa),np.concatenate(op)
def G(N,coupled,tau,mode,kF,kM,tau_k,rho,reps):
    A=np.zeros(reps);P=np.zeros(reps)
    for pl,kl,sign in ((FMp,kF,1),(MIPp,kM,-1)):
        zc=tau*rng.standard_normal(reps)
        for i in range(4):
            z=lg(pl[i])+(zc if mode=='common' else tau*rng.standard_normal(reps))
            sa,sp=cell(N,pl[i],kl[i],coupled,z,tau_k,rho)
            A+=sign*W4[i]*sa; P+=sign*W4[i]*sp
    return A,P
def calib(mode,rho,reps=2500):
    lo,hi=0.2,1.5
    for _ in range(9):
        t=(lo+hi)/2
        sd=np.mean([G(N,False,t,mode,np.ones(4),np.ones(4),0,rho,reps)[0].std() for N in (2,4)])
        lo,hi=(t,hi) if sd<0.065 else (lo,t)
    return (lo+hi)/2
if __name__=='__main__':
    reps=4000; ones=np.ones(4)
    kF=np.array([.85,.92,.96,.97]); kM=np.array([.60,.70,.78,.82])
    for name,mode,rho in (('A indep-per-n',"indep",0.0),('B common-over-n','common',0.0),('C indep + arm corr .1','indep',0.1)):
        tau=calib(mode,rho)
        print(f'== scenario {name}: tau_logit={tau:.3f}')
        rows={}
        for N in (2,4):
            a,p=G(N,False,tau,mode,ones,ones,0,rho,reps)
            print(f' C0 N={N}: mean G_arm {a.mean():.3f} sd {a.std():.4f} | mean G_pair {p.mean():.3f} sd {p.std():.4f} | sd ratio pair/arm {p.std()/a.std():.2f}, mean ratio {p.mean()/a.mean():.2f}')
            rows[('C0',N)]=(p.mean(),p.std())
            # C1 null (kappa=1 both) and kappa-scenario
            a1,p1=G(N,True,tau,mode,ones,ones,0,rho,reps); 
            a2,p2=G(N,True,tau,mode,kF,kM,0.5,rho,reps)
            print(f'   C1 null(k=1): sd G_pair {p1.std():.4f}; C1 kappa-scn: mean G_pair {p2.mean():.3f} sd {p2.std():.4f}')
            rows[('C1n',N)]=(p1.mean(),p1.std()); rows[('C1k',N)]=(p2.mean(),p2.std())
        # Delta_C seed-level: mean over 4 cfgs (N=2,4,2,4), G cells independent
        for lab in ('C1n','C1k'):
            var=sum(rows[(lab,N)][1]**2+rows[('C0',N)][1]**2 for N in (2,4,2,4))/16
            sd=np.sqrt(var); mean=np.mean([rows[(lab,N)][0]-rows[('C0',N)][0] for N in (2,4,2,4)])
            print(f' Delta_C[{lab}] true mean {mean:+.3f}, per-seed sd {sd:.4f}, SE(S=12) {sd/np.sqrt(12):.4f}, x1.2 -> {1.2*sd/np.sqrt(12):.4f}; SE(S=8) x1.2 {1.2*sd/np.sqrt(8):.4f}')
