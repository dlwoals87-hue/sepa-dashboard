import json,numpy as np,sys,zlib
D=json.load(open('/home/user/w/v2.json'));days=D['days'];P={d:i for i,d in enumerate(days)};SC=np.array(D['spy_close'])
S=[r for r in D['rows'] if r['book']=='SIG'];N=len(days);by={}
for r in S:
    r['i']=P[r['d']];r['k']=r['i']+r['hold'];by.setdefault(r['i']+1,[]).append(r)
# breadth of recent breakouts: closed in last 20 sessions, mean excess
cl=[[] for _ in range(N)]
for r in S:
    if r['closed']: cl[r['k']].append(r['ret']-r['spy'])
def recent(j,n=20):
    v=[x for q in cl[max(0,j-n+1):j+1] for x in q];return np.mean(v) if len(v)>=5 else None
rec=[recent(j) for j in range(N)]
A=min(by);END=max(by)+1
def sim(seed,rule,const=1.,cost=.001,a=A,b=END):
    rng=np.random.default_rng(seed);keys={}
    cash=1.;pos=[];eq=[1.];stage=1 if rule in('P1','P3') else 4;own=[];lose=0;half=False;ex=[]
    for j in range(a,b):
        E=eq[-1]
        if rule=='P3' and (j-a)%5==0 and rec[j-1] is not None: stage=min(4,stage+1) if rec[j-1]>0 else max(1,stage-1)
        held={r['t'] for r,_ in pos};c=[r for r in by.get(j,[]) if r['t'] not in held]
        # one fixed random score per trade so every rule sees the same draw
        c.sort(key=lambda r:zlib.crc32(f"{seed}{r['t']}{r['d']}".encode()))
        for r in c[:4-len(pos)]:
            f=stage/4 if rule in('P1','P3') else (.5 if half else 1) if rule=='P2' else const
            sz=min(E*.25*f,cash/(1+cost));cash-=sz*(1+cost);pos.append((r,sz))
        keep=[];val=0
        for r,sz in pos:
            if r['k']==j and r['closed']:
                g=1+r['ret']/100;cash+=sz*g*(1-cost);own.append(r['ret'])
                if r['ret']<0: lose+=1
                elif r['ret']>0: lose=0
                half=lose>=3
                if rule=='P1' and len(own)>=4: stage=min(4,stage+1) if np.mean(own[-4:])>0 else max(1,stage-1)
            else:
                m=r['path'][min(j-r['i']-1,len(r['path'])-1)];val+=sz*(1+m/100);keep.append((r,sz))
        pos=keep;eq.append(cash+val);ex.append(val/(cash+val))
    q=np.array(eq);dd=(1-q/np.maximum.accumulate(q)).max()*100;yr=(b-a)/252
    return ((q[-1]**(1/yr)-1)*100,dd,np.mean(ex)*100)
def spy(a,b):
    q=SC[a-1:b]/SC[a-1];return (q[-1]**(252/(b-a))-1)*100,(1-q/np.maximum.accumulate(q)).max()*100
M=int(sys.argv[1]);H=next(i for i,d in enumerate(days) if d>='2025')
for nm,a,b in(('ALL',A,END),('2023-24',A,H),('2025-26',H,END)):
    print(nm,days[a],days[b-1],'SPY cagr %.1f dd %.1f'%spy(a,b));full=np.array([sim(s,'C',1,a=a,b=b) for s in range(M)])
    show=lambda n,x:print(f"  {n:16} cagr {x[:,0].mean():6.1f} (10-90% {np.percentile(x[:,0],10):.1f}~{np.percentile(x[:,0],90):.1f}) dd {x[:,1].mean():5.1f} expo {x[:,2].mean():4.0f} ratio {x[:,0].mean()/x[:,1].mean():.2f} beatSPY {np.mean(x[:,0]>spy(a,b)[0])*100:.0f}%")
    show('always full',full)
    for p in('P1','P2','P3'):
        x=np.array([sim(s,p,a=a,b=b) for s in range(M)]);show(p,x)
        c=x[:,2].mean()/full[:,2].mean()
        y=np.array([sim(s,'C',c,a=a,b=b) for s in range(M)]);show(f' const {c:.2f}',y)
        d=x-y;print(f"     vs const: cagr {d[:,0].mean():+.2f} better {np.mean(d[:,0]>0)*100:.0f}%  dd {d[:,1].mean():+.2f} smaller {np.mean(d[:,1]<0)*100:.0f}%")
# does recent success predict next trades?
rng=np.random.default_rng(3);X=[(rec[r['i']],r['ret']-r['spy'],r['ret'],r['d'][:7]) for r in S if rec[r['i']] is not None]
g=np.array([x[0]>0 for x in X])
for nm,c in(('excess',1),('ret',2)):
    v=np.array([x[c] for x in X]);u,ix=np.unique([x[3] for x in X],return_inverse=True);W=[]
    G=lambda f:np.bincount(ix[f],v[f],len(u));C=lambda f:np.bincount(ix[f],minlength=len(u))
    p=rng.integers(0,len(u),(4000,len(u)));W=G(g)[p].sum(1)/C(g)[p].sum(1)-G(~g)[p].sum(1)/C(~g)[p].sum(1)
    print('predict',nm,'after good',g.sum(),v[g].mean().round(2),'after bad',(~g).sum(),v[~g].mean().round(2),'diff CI',np.percentile(W,[2.5,97.5]).round(2))

# is P3's edge real? same rule driven by the breadth series shifted in time (keeps its rhythm, breaks its link to the market)
true=rec[:];T=range(40);L=END-A
def edge():
    x=np.array([sim(s,'P3') for s in T]);c=x[:,2].mean()/FULL[:,2].mean();y=np.array([sim(s,'C',c) for s in T]);return (x-y)[:,0].mean()
FULL=np.array([sim(s,'C',1) for s in T]);base=edge();nul=[]
for off in range(40,L-40,12):
    seg=true[A-1:END];rec[A-1:END]=seg[off:]+seg[:off];nul.append(edge())
nul=np.array(nul);print('P3 edge',round(base,2),'shifted: mean',nul.mean().round(2),'sd',nul.std().round(2),'share>=real',np.mean(nul>=base).round(3),len(nul))
for n in(10,30,40,60):
    rec[:]=[recent(j,n) for j in range(N)];print('P3 window',n,'edge',round(edge(),2))
