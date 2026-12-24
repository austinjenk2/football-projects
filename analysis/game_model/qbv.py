import inj as I,tm,numpy as np,pandas as pd,json
from sklearn.linear_model import Ridge
o=I.o;tm.run.TQ={};R,ST=tm.run(.075,1/400,.6);f=tm.feats(R)
q90=lambda i:(lambda a:-.10 if a is None else (a[1]+150*-.10)/(a[0]+150))(ST['Q'].get(i))
W=json.load(open('week.json'));print('starters',sorted([(p[10],p[0]) for g in W['g'][:16] for t in(g['h'],g['a']) for p in t['p'] if p[11]],reverse=True)[:8],[(p[0],p[10]) for t in(W['g'][1]['a'],) for p in t['p'] if p[1]=='QB'])
# market: how far does the line move when a team changes quarterback from one game to the next?
L=pd.concat([o.assign(t=o.home_team,u=o.away_team,s=o.spread_line,q=R.hq,qo=R.aq,id=o.home_qb_id,b=R.ho+R.ad,p=R.hpo+R.apd,b2=R.ao+R.hd,p2=R.apo+R.hpd,h=1),o.assign(t=o.away_team,u=o.home_team,s=-o.spread_line,q=R.aq,qo=R.hq,id=o.away_qb_id,b=R.ao+R.hd,p=R.apo+R.hpd,b2=R.ho+R.ad,p2=R.hpo+R.apd,h=0)]).sort_values(['t','season','week'])
L=L[(L.season>=2014)&L.s.notna()&L.id.notna()]
X=pd.DataFrame({'b':L.b-L.b2,'p':L.p-L.p2,'h':L.h,'qo':L.qo});own=Ridge(1).fit(X,L.s);L['res']=L.s-own.predict(X)
g=L.groupby(['t','season']);L['pid']=g.id.shift(1);L['pres']=g.res.transform(lambda v:v.shift(1).rolling(3,min_periods=1).mean());L['pq']=g.q.shift(1);L['stay']=g.id.transform(lambda v:(v.shift(1)==v.shift(2)))
c=L[(L.id!=L.pid)&L.pid.notna()&L.pres.notna()];d=(c.res-c.pres);dq=(c.q-c.pq)
for lo,hi in((-.6,-.2),(-.2,-.1),(-.1,0),(0,.1),(.1,.2),(.2,.6)):
    k=(dq>lo)&(dq<=hi);print(lo,hi,k.sum(),'market moved',d[k].mean().round(2),'q diff',dq[k].mean().round(3))
z=np.polyfit(dq,d,1);print('points per q',z.round(2));m=Ridge(1).fit(X.assign(q=L.q).drop(columns='qo').assign(qd=L.q-L.qo)[['b','p','h','qd']],L.s);print('line per qd',m.coef_.round(2))
top=c[c.pq>.10];print('top starter lost',len(top),(top.res-top.pres).mean().round(2),(top.q-top.pq).mean().round(3))
