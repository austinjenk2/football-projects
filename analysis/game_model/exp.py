import pandas as pd,numpy as np,warnings,time,pickle;warnings.filterwarnings('ignore')
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier as H
from feat import *
d=pd.read_pickle('D.pkl')
m=d.down.notna()&d.yardline_100.between(1,99)&(d.ydstogo>0)&d.game_half.isin(['Half1','Half2'])&d.posteam.notna()&d.play_type.isin(['run','pass','punt','field_goal','no_play','qb_kneel','qb_spike'])&d.score_differential.notna()&d.posteam_timeouts_remaining.notna()
q=d[m].reset_index(drop=True);S=q.season.values;t0=time.time()
Xe=epX(q.yardline_100,q.down,q.ydstogo,q.half_seconds_remaining,q.posteam_timeouts_remaining,q.defteam_timeouts_remaining);V=np.array([7,3,2,-7,-3,-2,0.])
def fitep(k):return [MLPClassifier((40,24),activation='tanh',alpha=1e-3,batch_size=1024,learning_rate_init=2e-3,max_iter=25,early_stopping=True,validation_fraction=.05,n_iter_no_change=4,random_state=s).fit(Xe[k],q.cls[k]) for s in(1,2)]
E1=fitep((S>=2012)&(S<=2020));q['e1']=np.mean([c.predict_proba(Xe) for c in E1],0)@V;print('ep',time.time()-t0,flush=True)
E2=fitep((S>=2016)&(S<=2024));q['e2']=np.mean([c.predict_proba(Xe) for c in E2],0)@V
act=V[q.cls];h=(S>=2025)&q.ep.notna().values
for c in('e1','e2','ep'):print(c,'RMSE 25-26',np.sqrt(((q[c]-act)[h]**2).mean()).round(4))
pickle.dump((E1,E2),open('ep.pkl','wb'));q.to_pickle('Q.pkl')
