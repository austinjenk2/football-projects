import pandas as pd,numpy as np,pickle,time
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from feat import *
d=pd.read_pickle('D.pkl')
m=d.down.notna()&d.yardline_100.between(1,99)&(d.ydstogo>0)&d.game_half.isin(['Half1','Half2'])&d.posteam.notna()&d.play_type.isin(['run','pass','punt','field_goal','no_play','qb_kneel','qb_spike'])&d.score_differential.notna()&d.posteam_timeouts_remaining.notna()
q=d[m].copy().reset_index(drop=True);tr=(q.season<=2024).values;te=~tr;print(tr.sum(),te.sum())
Xe=epX(q.yardline_100,q.down,q.ydstogo,q.half_seconds_remaining,q.posteam_timeouts_remaining,q.defteam_timeouts_remaining)
V=np.array([7,3,2,-7,-3,-2,0.])
t0=time.time();E=[]
for s in (1,2):
    c=MLPClassifier((40,24),activation='tanh',alpha=1e-3,batch_size=1024,learning_rate_init=2e-3,max_iter=25,early_stopping=True,validation_fraction=.05,n_iter_no_change=4,random_state=s).fit(Xe[tr],q.cls[tr]);E.append(c);print('ep',s,c.n_iter_,time.time()-t0)
P=np.mean([c.predict_proba(Xe) for c in E],0);q['e']=P@V
act=V[q.cls]
def ll(P,y):return -np.log(np.clip(P[np.arange(len(y)),y],1e-6,1)).mean()
h=te;print('EP logloss test',ll(P[h],q.cls.values[h]),'base',ll(np.tile(np.bincount(q.cls[tr],minlength=7)/tr.sum(),(h.sum(),1)),q.cls.values[h]))
ok=h&q.ep.notna().values
print('EP RMSE mine',np.sqrt(((q.e-act)[ok]**2).mean()),'nflverse',np.sqrt(((q.ep-act)[ok]**2).mean()),'corr',q.e[ok].corr(q.ep[ok]))
b=pd.cut(q.e[h],[-9,-1,0,1,2,3,4,5,9]);print(pd.DataFrame({'p':q.e[h],'a':act[h]}).groupby(b,observed=True).agg(['mean','size']).round(2).to_string())
Xw=wpX(q.score_differential,q.e,q.game_seconds_remaining,q.half_seconds_remaining,q.yardline_100,q.down,q.ydstogo,q.spr,q.posteam_timeouts_remaining,q.defteam_timeouts_remaining,q.ko2)
np.save('Xw.npy',Xw)
W=[];w=(q.won!=.5).values;yy=(q.won==1).values.astype(int)
for s in (1,2,3):
    c=MLPClassifier((32,16),activation='tanh',alpha=.3,batch_size=2048,learning_rate_init=1e-3,max_iter=8,random_state=s).fit(Xw[tr&w],yy[tr&w]);W.append(c);print('wp',s,c.n_iter_,time.time()-t0)
q['w']=np.mean([c.predict_proba(Xw)[:,1] for c in W],0)
def rep(c,z=h&w):
    p=np.clip(q[c].values[z],1e-4,1-1e-4);y=yy[z];k=~np.isnan(p);p,y=p[k],y[k];print(f'{c:9s} ll {-(y*np.log(p)+(1-y)*np.log(1-p)).mean():.4f} brier {((p-y)**2).mean():.4f} acc {((p>.5)==y).mean():.4f} n {len(y)}')
g=HistGradientBoostingClassifier(max_iter=200,learning_rate=.05,min_samples_leaf=400).fit(Xw[tr&w],yy[tr&w]);q['gb']=g.predict_proba(Xw)[:,1]
for c in('w','gb','wp','vegas_wp'):rep(c)
for a,b in((1800,3601),(900,1800),(300,900),(0,300)):
    print('sec',a,b)
    for c in('w','vegas_wp'):rep(c,h&w&(q.game_seconds_remaining>=a).values&(q.game_seconds_remaining<b).values)
b=pd.cut(q.w[h&w],np.arange(0,1.01,.1));print(pd.DataFrame({'p':q.w[h&w],'a':yy[h&w]}).groupby(b,observed=True).agg(['mean','size']).round(3).to_string())
q.to_pickle('Q.pkl');pickle.dump((E,W),open('M.pkl','wb'))
