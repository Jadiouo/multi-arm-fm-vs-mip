# Copied unchanged (apart from this line) from .scratch/narm_v1_calc/calib.py (gitignored scratch), 2026-11-08, so the narm-prerun tag can pin it (plan s14 item 7).
import numpy as np, sys, json
sys.path.insert(0,'.')
from dpm import arm
from scipy.optimize import brentq
def rms(k,sig,num=200000,seed=1):
    q0=arm.jitter_q0(k,num,seed,sig,'full'); p=arm.fk(q0)-arm.START
    return float(np.sqrt((p**2).sum(1).mean()))
out={}
print('platform-1 sigma=0.02 -> RMS',{k:round(rms(k,0.02),4) for k in (2,3,5,8,12,16,20,26,34)})
for k in (2,4,8,16,32):
    for rho in (0.017,0.033,0.05):
        s=brentq(lambda s: rms(k,s,100000,1)-rho,0.002,0.3,xtol=1e-7)
        chk=[rms(k,s,100000,sd) for sd in (11,12,13)]
        q0=arm.jitter_q0(k,100000,21,s,'full'); eps=q0-arm.start_posture(k); p=arm.fk(q0)-arm.START
        out[(k,rho)]=s
        print(f'k={k:2d} rho0={rho:.3f} sigma_joint={s:.4f} RMS(seed1)={rms(k,s,100000,1):.4f} check seeds11-13={[round(c,4) for c in chk]} y_sd={p[:,1].std():.4f} |eps|rms={np.sqrt((eps**2).sum(1).mean()):.4f}')
# finite-sample RMS spread for n=200 / 300 draws (what a seed would realize)
s=out[(8,0.033)]
r=[np.sqrt(((arm.fk(arm.jitter_q0(8,200,sd,s,'full'))-arm.START)**2).sum(1).mean()) for sd in range(300)]
print('k=8 rho0=.033 sigma',round(s,4),': RMS over 200-draw samples: mean %.4f sd %.4f (5-95%%: %.4f-%.4f)'%(np.mean(r),np.std(r),*np.percentile(r,[5,95])))
