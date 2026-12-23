import json,numpy as np
R=json.load(open('/home/user/w/v2.json'))['rows']
E=lambda s:np.array([r['ret']-r['spy'] for r in s])
rng=np.random.default_rng(0)
def ci(v,s,key=lambda r:r['d'][:7],n=40000):
    rng=np.random.default_rng(0);m={};
    for x,r in zip(v,s): a=m.setdefault(key(r),[0,0]);a[0]+=x;a[1]+=1
    M=np.array(list(m.values()));i=rng.integers(0,len(M),(n,len(M)))
    z=M[i].sum(1);q=z[:,0]/z[:,1];return np.percentile(q,[2.5,97.5]).round(2)
def ci2(f,n=40000):
    rng=np.random.default_rng(0)
    m={}
    for r in R:
        v=f(r)
        if v is None: continue
        a=m.setdefault(r['d'][:7],[0,0,0,0]);x=r['ret']-r['spy'];j=0 if v else 2;a[j]+=x;a[j+1]+=1
    M=np.array(list(m.values()));z=M[rng.integers(0,len(M),(n,len(M)))].sum(1)
    with np.errstate(all='ignore'):q=z[:,0]/z[:,1]-z[:,2]/z[:,3]
    return np.nanpercentile(q,[2.5,97.5]).round(2)
def three(r):
    if r['eps'] is None:return None
    return r['chart'] and r['rs90'] and r['eps']
months=len({r['d'][:7] for r in R});print(len(R),'months',months,R[0]['d'],R[-1]['d'],'closed',sum(r['closed'] for r in R))
def show(n,s):
    r=np.array([x['ret'] for x in s]);e=E(s);print(f"{n}: {len(s)} /mo {len(s)/43:.1f} ret {r.mean():.2f} spy {r.mean()-e.mean():.2f} ex {e.mean():.2f} win {100*(r>0).mean():.1f} w {r[r>0].mean():.2f} l {r[r<=0].mean():.2f} hold {np.mean([x['hold'] for x in s]):.1f} CI {ci(e,s)}")
steps=[R];show('all',R)
for n,f in [('buy',lambda r:r['app'] and r['calm']),('rs90',lambda r:r['rs90']),('chart',lambda r:r['chart']),('eps',lambda r:r['eps'])]:
    steps.append([r for r in steps[-1] if f(r)]);show(n,steps[-1])
for n,f in [('calm',lambda r:r['calm']),('app',lambda r:r['app']),('chart',lambda r:r['chart']),('rs90',lambda r:r['rs90']),('line',lambda r:r['line']),('eps',lambda r:r['eps']),('three',three),('above',lambda r:r['above'])]:
    show(n+' Y',[r for r in R if f(r) is not None and f(r)]);show(n+' N',[r for r in R if f(r) is not None and not f(r)]);print('   diff',ci2(f))
for i,n in enumerate(['raise','sma50','d60']):
    show(n,[{**r,'ret':r['ex'][i][0],'spy':r['ex'][i][1],'hold':r['ex'][i][2]} for r in steps[1]])
import json
o=lambda x:round(float(x),1)+0.0
def cell(s):
    e=E(s);r=np.array([x['ret'] for x in s]);c=ci(e,s)
    return dict(n=len(s),avg_pct=o(r.mean()),spy_pct=o(r.mean()-e.mean()),excess_pct=o(e.mean()),win_rate_pct=o(100*(r>0).mean()),avg_win_pct=o(r[r>0].mean()),avg_loss_pct=o(r[r<=0].mean()),hold_days=round(float(np.mean([x['hold'] for x in s]))),clear=bool(c[0]>0 or c[1]<0))
Q=[("시장 상태",lambda r:r['calm']),("현재 앱의 VCP 판정",lambda r:r['app']),("차트 VCP 판정",lambda r:r['chart']),("상대강도",lambda r:r['rs90']),("RS 라인 6주",lambda r:r['line']),("실적 (EPS·매출 15% 이상)",lambda r:r['eps']),("차트 VCP + RS 90 + 실적",three),("다음 날 시가",lambda r:r['above'])]
G={}
for q,f in Q:
    y=[r for r in R if f(r) is not None and f(r)];n=[r for r in R if f(r) is not None and not f(r)];c=ci2(f)
    G[q]=dict(rows=[cell(y),cell(n)],diff_pct=o(E(y).mean()-E(n).mean()),clear=bool(c[0]>0 or c[1]<0))
S=[dict(label=l,per_month=round(len(s)/43),**cell(s)) for l,s in zip(["추세·거래량 돌파 전부","앱이 실제 사는 조건","+ RS 90 이상","+ 차트 VCP 충족","+ 실적 합격"],steps)]
X=[dict(label="지금 추적기 규칙 (1/3씩 익절, 20일선)",**cell(steps[1]))]+[dict(label=l,**cell([{**r,'ret':r['ex'][i][0],'spy':r['ex'][i][1],'hold':r['ex'][i][2]} for r in steps[1]])) for i,l in enumerate(["손절선만 올리며 보유","50일선 이탈 때 매도","60거래일 보유"])]
J=dict(period="2022-12~2026-07",source="branch research/verify-4108: backtest_v2.py (live rules, rechecked on 100 random days with recheck_v2.py). clear = 95% month-block bootstrap interval excludes zero",all=cell(R),steps=S,bought_step=1,groups=G,exits=X)
json.dump(J,open('/home/user/sepa-dashboard/data/scorecard_reference.json','w'),ensure_ascii=False,indent=1)
for s in S+X:print(s)
for q,g in G.items():print(q,g['clear'],g['diff_pct'],[(c['n'],c['excess_pct']) for c in g['rows']])
