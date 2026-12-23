import json,numpy as np
D=json.load(open('/home/user/w/v2.json'));R=D['rows'];rng=np.random.default_rng(1)
old=json.load(open('/home/user/w/rows.json'))
def boot(v,mo,n=4000):
    v=np.array(v);u,ix=np.unique(mo,return_inverse=True);S=np.bincount(ix,v);C=np.bincount(ix)
    p=rng.integers(0,len(u),(n,len(u)));return np.percentile(S[p].sum(1)/C[p].sum(1),[2.5,97.5]).round(2)
def st(n,rs):
    r=np.array([x['ret'] for x in rs]);e=np.array([x['ret']-x['spy'] for x in rs]);mo=[x['d'][:7] for x in rs]
    print(f"{n:28}{len(rs):6} win {np.mean(r>0)*100:.1f} avgwin {r[r>0].mean():.2f} avgloss {r[r<=0].mean():.2f} mean {r.mean():.2f} {boot(r,mo)} excess {e.mean():.2f} {boot(e,mo)} hold {np.mean([x['hold'] for x in rs]):.0f}")
S=[r for r in R if r['book']=='SIG']
K=['t','d','ret','spy','hold','app','calm','closed']
old=[r if isinstance(r,dict) else dict(zip(K,r)) for r in old]
for r in old: r['book']='SIG' if r['app'] and r['calm'] else 'x'
st('OLD 4108',[r for r in old if r['book']=='SIG']);st('NEW all books',R);st('NEW SIG',S)
st('CTRL',[r for r in R if r['book']=='CTRL']);st('SHADOW',[r for r in R if r['book']=='SHADOW'])
a=[r for r in S if r['rs90']];st('rs90',a);b=[r for r in a if r['line']];st('+line',b);b=[r for r in b if r['eps']];st('+eps',b);st('+chart',[r for r in b if r['chart']]);st('chart only',[r for r in S if r['chart']])
for y in('2023','2024','2025','2026'):st(y,[r for r in S if r['d'][:4]==y])
print(S[0]['d'],S[-1]['d'],sum(not r['closed'] for r in S), all(len(r['path'])==r['hold']-(1 if r['closed'] else 0) for r in S))
o={(r['t'],r['d']) for r in old if r['book']=='SIG'};n={(r['t'],r['d']) for r in S};print('common',len(o&n),'old only',len(o-n),'new only',len(n-o))
