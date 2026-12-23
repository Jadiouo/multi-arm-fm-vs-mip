# Copied unchanged (apart from this line) from .scratch/narm_v2_calc/spair.py (gitignored scratch), 2026-11-08, so the narm-prerun tag can pin it (plan s14 item 7).
# s_pair noise and Delta_C power (v2, S2). numpy only. fixed seeds.
import numpy as np
from scipy import stats
rng=np.random.default_rng(20261109)
E=300; NS=[50,200,800,3200]
W4=np.array([.5,1,1,.5])/3.0           # trapezoid on log2 n, normalised
FMp=np.array([.85,.92,.96,.97]); MIPp=np.array([.68,.78,.84,.86])   # assumed arm success levels (G_arm ~ .13), 推論
def lg(p): return np.log(p/(1-p))
def sg(x): return 1/(1+np.exp(-x))
def cell(N,p,kappa,coupled,tau_p,tau_k,reps,chunk=400):
    """reps independent 'cells' (each = one trained policy, E episodes). returns s_arm, s_pair arrays."""
    out_a=[];out_p=[]
    for st in range(0,reps,chunk):
        r=min(chunk,reps-st)
        pp=sg(lg(p)+tau_p*rng.standard_normal(r))          # policy quality (training-seed noise)
        arms=rng.random((r,E,N))<pp[:,None,None]
        if coupled:
            kk=sg(lg(kappa)+tau_k*rng.standard_normal(r))
            flip=rng.random((r,E,max(N-1,1)))>kk[:,None,None]    # Markov chain: next arm same side w.p. kappa
            same=~flip                                            # pair (i,i+1) same side (side_i xor side_{i+1} = flip)
        else: same=np.ones((r,E,max(N-1,1)),bool)
        pair=arms[:,:,:-1]&arms[:,:,1:]&same[:,:,:N-1]
        out_a.append(arms.mean((1,2))); out_p.append(pair.mean((1,2)))
    return np.concatenate(out_a),np.concatenate(out_p)
def Gseed(N,coupled,tau_p,tau_k,kF,kM,reps):
    """per-seed G (AUC_FM - AUC_MIP), for s_arm and s_pair, reps seeds; independent training per n and method."""
    res={}
    A=0;P=0
    for m,pl,kl,sign in (('FM',FMp,kF,1),('MIP',MIPp,kM,-1)):
        a=np.zeros(reps);pp=np.zeros(reps)
        for i,n in enumerate(NS):
            sa,sp=cell(N,pl[i],kl[i],coupled,tau_p,tau_k,reps)
            a+=W4[i]*sa; pp+=W4[i]*sp
        A+=sign*a; P+=sign*pp
    return A,P
if __name__=='__main__':
    ones=np.ones(4)
    import sys
    reps=3000
    # calibrate tau_p so that sd(G_arm), N=2 and 4 averaged = .065 (C0)
    print('calibration (C0, s_arm): tau -> sd G_arm at N=2,4')
    best=None
    for tau in (0.30,0.40,0.50,0.60,0.70):
        sd=[Gseed(N,False,tau,0,ones,ones,reps)[0].std() for N in (2,4)]
        print(tau,np.round(sd,4),round(float(np.mean(sd)),4))
