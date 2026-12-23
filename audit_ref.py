import pickle, sys, numpy as np, pandas as pd
from config import DEFAULT_CONFIG
from pattern_engine import detect_vcp_pattern
o=pickle.load(open(sys.argv[1] if len(sys.argv)>1 else "ohlcv_cache.pkl","rb"))["ohlcv_map"]
spy=o["SPY"];idx=spy.index;N=len(idx)
names=[t for t,d in o.items() if t not in("SPY","QQQ","IWM") and d is not None and len(d)>=253]
m={f:pd.DataFrame({t:o[t][f] for t in names}).reindex(idx).astype("float64") for f in("Open","High","Low","Close","Volume")};c=m["Close"]
rs=sum(w*(c/c.shift(n)-1).rank(axis=1,pct=True) for w,n in((.4,63),(.3,126),(.3,252)));rank=(rs.rank(axis=1,pct=True)*98+1).round()
s50,s150,s200=(c.rolling(n).mean() for n in(50,150,200))
liquid=((c*m["Volume"]).rolling(50).mean()>=10e6)&(c>=15)
tt=(c>s50)&(s50>s150)&(s150>s200)&(s200>s200.shift(20))&(rank>=70)&(c>=m["Low"].rolling(252).min()*1.3)&(c>=m["High"].rolling(252).max()*.75)
piv=m["High"].shift(1).rolling(60).max();vr=m["Volume"]/m["Volume"].shift(1).rolling(50).mean()
up=(c>piv);steps=[("유동성",liquid),("+추세10조건",liquid&tt),("+60일 고점 돌파",liquid&tt&up),("+거래량 1.4배",liquid&tt&up&(vr>=1.4)),("+5% 이내",liquid&tt&up&(vr>=1.4)&(c<=piv*1.05))]
print("[AUD] 종목",len(names),"하루 평균(2022-12-07~)",[(n,round(float(x.iloc[260:].sum(axis=1).mean()),1)) for n,x in steps])
hit=steps[-1][1];loose=steps[3][1]
print("[AUD] 월별",dict((str(k),int(v)) for k,v in hit.iloc[260:].sum(axis=1).groupby(idx[260:].to_period("Q")).sum().items()))
for i in range(N-14,N):
    d=idx[i].strftime("%Y-%m-%d");L=[]
    for t in np.array(names)[loose.iloc[i].values]:
        f=pd.DataFrame({k:m[k][t] for k in m}).iloc[:i+1].dropna()
        L.append(f"{t}:{detect_vcp_pattern(f,DEFAULT_CONFIG['vcp'])['pattern_status'][:9]}:{piv[t].iloc[i]:.2f}:{vr[t].iloc[i]:.2f}:rs{int(rank[t].iloc[i])}{'' if c[t].iloc[i]<=piv[t].iloc[i]*1.05 else ':over5'}")
    print("[AUD]",d,"유동성",int(liquid.iloc[i].sum()),"추세합격",int((liquid&tt).iloc[i].sum()),"돌파",L,flush=True)
i=N-1;print("[AUD] LAST",";".join(sorted(np.array(names)[(liquid&tt).iloc[i].values])))
