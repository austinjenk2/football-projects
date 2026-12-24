from stf import *
from sklearn.ensemble import HistGradientBoostingRegressor as HR
import pickle
b1=((s+e*.9+spr*t)/13/sd).astype(np.float32);D1=lgt(dpv(s+e-1.3,T)).astype(np.float32)
G=np.column_stack([s,T,hs,b1,D1,s/13/sd,spr,spr*t,yl,dn,ds,e,q.posteam_timeouts_remaining,q.defteam_timeouts_remaining,ko,hm]).astype(np.float32);k=has
c=sg(np.mean([HR(max_iter=700,learning_rate=.08,max_leaf_nodes=63,min_samples_leaf=60,l2_regularization=1,random_state=i).fit(G[k],lg(pub)[k]).predict(G) for i in(1,2)],0))
p,M=st(lg(c),['qb','total'],1e-4,w&(S>=2016));np.save('teach.npy',p);np.save('S.npy',np.full(len(S),2000));pickle.dump(M,open('stack.pkl','wb'))
for a,b in((2016,2020),(2021,2024),(2025,2026)):
    z_=w&(S>=a)&(S<=b);print(a,b,'slope',LR(C=1e4).fit(lg(p[z_]).reshape(-1,1),y[z_]).coef_[0][0].round(3),'LL',L(p,z_).round(4),'public',L(pub,z_).round(4))
