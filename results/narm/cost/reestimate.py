import json, glob, statistics as st, numpy as np
L=lambda f:[json.loads(l) for l in open(f)]
p1=L('results/narm/p1/p1_c0.jsonl')
tune=[r for f in glob.glob('results/narm/tune/*.jsonl') for r in L(f)]
def cap(r): return {256:'S',512:'M',1024:'L'}[r['width']]+('' if r['steps'] in (24000,48000) else '?')
# training-time factor: tuned vs P1 setting, same configs/n in tuning
def mtrain(m,nm,c): v=[r['secs_train'] for r in tune if r['method']==m and r['act_norm']==nm and cap(r)==c]; return st.mean(v)
fFM=mtrain('FlowMatching','zscore','L')/mtrain('FlowMatching','zscore','M')
fMIP=mtrain('MIP','minmax','M')/mtrain('MIP','minmax','S')
print('train factor FM L/M=%.3f MIP M/S=%.3f'%(fFM,fMIP))
# P1 wall coefficient
p1wall=2862; s=sum(r['secs'] for r in p1)+sum(r['secs'] for r in L('results/narm/p1/p1_c1.jsonl'))
coef=p1wall/s; print('P1 wall/sum(secs)=%.3f'%coef)
# per (method,N,k): non-train secs; demo secs linear in n per (N,k)
other={};train={};demo={}
for r in p1:
    key=(r['method'],r['n_arms'],r['n_links'])
    other.setdefault(key,[]).append(r['secs_eval']+r['secs_probe']+r['secs_probe16'])
    train.setdefault(r['method'],{}).setdefault(r['n_arms'],[]).append(r['secs_train'])
    demo.setdefault((r['n_arms'],r['n_links']),{}).setdefault(r['n_demos'],[]).append(r['secs_demo'])
def demo_s(N,k,n):
    # per-arm-link unit time from P1 (N,k) nearest available: use rate per (n*N) averaged over P1
    rates=[st.mean(v)/(nn*NN) for (NN,kk),d in demo.items() for nn,v in d.items()]
    return st.mean(rates)*n*N
def other_s(m,N,k):
    ks=[st.mean(v) for (mm,NN,kk),v in other.items() if mm==m and NN==N]
    return st.mean(ks)
F={'FlowMatching':fFM,'MIP':fMIP}
jobs={'J4a N=1':(1,['1x8','1x16','1x32'],12),'J4b N=2':(2,['2x4','2x8','2x16'],12),
      'J4c N=4 (每半)':(4,['4x2','4x4','4x8'],6),'J4d N=8 (每半)':(8,['8x2','8x4'],6)}
ns=[50,200,800,3200]
for j,(N,cf,S) in jobs.items():
    tot=0
    for c in cf:
        k=int(c.split('x')[1])
        for n in ns:
            for m in F:
                tot+=S*(st.mean(train[m][N])*F[m]+other_s(m,N,k)+demo_s(N,k,n)/2)
    print('%s cells=%d sum_secs=%.2fh wall(P1 coef)=%.2fh wall(coef 0.6)=%.2fh'%(j,len(cf)*4*2*S,tot/3600,tot*coef/3600,tot*0.6/3600))
# --- J5-J7
wFM=mtrain('FlowMatching','zscore','M')/mtrain('FlowMatching','zscore','S')
wMIP=mtrain('MIP','minmax','M')/mtrain('MIP','minmax','S')
print('width x2 factor (S->M, assumed to hold one step up): FM %.3f MIP %.3f'%(wFM,wMIP))
def job(cfgs,ns_,S,extra={'FlowMatching':1,'MIP':1}):
    tot=0
    for c in cfgs:
        N,k=map(int,c.split('x'))
        for n in ns_:
            for m in F: tot+=S*(st.mean(train[m][N])*F[m]*extra[m]+other_s(m,N,k)+demo_s(N,k,n)/2)
    return tot
J={'J5a c1_D16':job(['2x8','4x4'],ns,12),'J5b c1_D32':job(['2x16','4x8'],ns,12),
   'J6 s1_width2':job(['4x4','2x16','4x8','8x4'],[200,800],4,{'FlowMatching':wFM,'MIP':wMIP}),
   'J6 s1_steps2':job(['4x4','2x16','4x8','8x4'],[200,800],4,{'FlowMatching':2,'MIP':2}),
   'J7 s2_nc1':job(['4x4','2x4'],[200,800],8),'J7 s2_nc2':job(['4x4','2x4'],[200,800],8)}
for j,t in J.items(): print('%s sum=%.2fh wall(P1 coef)=%.2fh wall(0.6)=%.2fh'%(j,t/3600,t*coef/3600,t*0.6/3600))
