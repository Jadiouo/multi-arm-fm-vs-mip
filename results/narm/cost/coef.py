import sys,json,statistics as st; sys.path.insert(0,'scripts/narm_calc/v2'); import cost as C
rows=[json.loads(l) for l in open('results/narm/p1/p1_c0.jsonl')]
M={'FlowMatching':'FM','MIP':'MIP'}; coef={}
for N in (1,2,4,8):
    rr=[r for r in rows if r['n_arms']==N]
    meas=st.mean(r['secs'] for r in rr)
    mod=st.mean(C.cell(M[r['method']],N,r['n_links'],r['n_demos'])+C.demo(N,r['n_links'],r['n_demos'])/2 for r in rr)
    coef[N]=meas/mod; print('N=%d measured %.1fs model %.1fs coef %.3f'%(N,meas,mod,coef[N]))
mult={'FM':2.499,'MIP':1.038}
J={'J4a':([(1,8),(1,16),(1,32)],12),'J4b':([(2,4),(2,8),(2,16)],12),'J4c (每半)':([(4,2),(4,4),(4,8)],6),'J4d (每半)':([(8,2),(8,4)],6),
   'J5a':([(2,8),(4,4)],12),'J5b':([(2,16),(4,8)],12)}
tot=0
for j,(cf,S) in J.items():
    h=sum(C.block([c],['FM','MIP'],C.NS,S,mults=mult)[1]*coef[c[0]] for c in cf)
    print('%s model×coef %.2fh wall(0.6) %.2fh'%(j,h,h*0.6))
