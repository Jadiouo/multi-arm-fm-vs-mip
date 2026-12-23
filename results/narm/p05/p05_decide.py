import json,glob,math,collections
rows=[]
for f in sorted(glob.glob('results/narm/p05/*.jsonl')):
    rs=[json.loads(l) for l in open(f)]
    assert len(rs)==6,(f,len(rs))
    for r in rs: r['_f']=f
    rows+=rs
print('rows',len(rows),'shas',collections.Counter(r['git_sha'][:7] for r in rows),'dirty',set(r['git_dirty'] for r in rows))
print('seeds',sorted(set(r['seed'] for r in rows)),sorted(set(r['eval_seed'] for r in rows)),sorted(set(r['demo_seed'] for r in rows)))
sig={(2,25):0.03032,(2,40):0.04853,(8,25):0.01835,(8,40):0.02936,(32,25):0.00962,(32,40):0.01539,(2,17):0.02062,(2,33):0.04003,(2,50):0.06068,(8,17):0.01247,(8,33):0.02422,(8,50):0.03672,(32,17):0.00654,(32,33):0.01269,(32,50):0.01925}
D={}
for r in rows:
    k=r['n_links']; rr=int(r['_f'].split('_r')[-1].split('.')[0])
    assert abs(r['q0_jitter']-sig[(k,rr)])<1e-9 and r['q0_jitter_train'] and r['q0_jitter_mode']=='full'
    D[(r['method'],k,rr,r['seed_idx'],r['n_demos'])]=r
mean=lambda xs:sum(xs)/len(xs)
out={}
print('\nk  rho | FM    MIP   G     seeds+  expert(min) | FM200 FM800 MIP200 MIP800 | secs FM/MIP')
RR=sorted(set(int(f.split('_r')[-1].split('.')[0]) for f in glob.glob('results/narm/p05/*.jsonl')))
for rr in RR:
  ok={'a':True,'b':True,'c':True,'d':True}
  for k in (2,8,32):
    fm=[D[('FlowMatching',k,rr,s,n)]['norm_success'] for s in range(3) for n in (200,800)]
    mp=[D[('MIP',k,rr,s,n)]['norm_success'] for s in range(3) for n in (200,800)]
    gs=[mean([D[('FlowMatching',k,rr,s,n)]['norm_success']-D[('MIP',k,rr,s,n)]['norm_success'] for n in (200,800)]) for s in range(3)]
    ex=min(D[(m,k,rr,s,n)]['expert_success'] for m in ('FlowMatching','MIP') for s in range(3) for n in (200,800))
    F,M=mean(fm),mean(mp); G=F-M; pos=sum(g>0 for g in gs)
    byn=lambda m,n:mean([D[(m,k,rr,s,n)]['norm_success'] for s in range(3)])
    sec=lambda m:mean([D[(m,k,rr,s,n)]['secs'] for s in range(3) for n in (200,800)])
    if M<0.10: ok['a']=False
    if k in (8,32) and F>=0.95: ok['b']=False
    if k in (2,8) and not (G>0 and pos>=2): ok['c']=False
    if ex<0.98: ok['d']=False
    out[f'{k}_{rr}']=dict(FM=F,MIP=M,G=G,seeds_pos=pos,expert_min=ex,secs_FM=sec('FlowMatching'),secs_MIP=sec('MIP'))
    print(f'{k:2d} {rr/1000:.3f} | {F:.3f} {M:.3f} {G:+.3f}  {pos}/3   {ex:.3f}      | {byn("FlowMatching",200):.3f} {byn("FlowMatching",800):.3f} {byn("MIP",200):.3f} {byn("MIP",800):.3f} | {sec("FlowMatching"):.0f}/{sec("MIP"):.0f}')
  out[f'pass_{rr}']=ok
  print('  rules',ok,'ALL' if all(ok.values()) else '')
passing=[rr for rr in RR if all(out[f'pass_{rr}'].values())]
best=min(passing,key=lambda rr:abs(math.log(rr/33))) if passing else None
print('\npassing',passing,'rho0* =',best and best/1000)
out['passing']=passing; out['rho0_star']=best and best/1000
import os; os.makedirs('.scratch/narm_p05',exist_ok=True)
json.dump(out,open('.scratch/narm_p05/decision.json','w'),indent=1)
