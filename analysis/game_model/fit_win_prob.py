import pandas as pd,numpy as np,warnings,pickle;warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
import feat
from feat import *
q=pd.read_pickle('Q.pkl')
a=(q.score_differential,q.e,q.game_seconds_remaining,q.half_seconds_remaining,q.yardline_100,q.down,q.ydstogo,q.spr,q.posteam_timeouts_remaining,q.defteam_timeouts_remaining,q.ko2)
X2=wpX2(*a);w=(q.won!=.5).values;y=(q.won==1).values.astype(int);S=q.season.values;late=(q.game_seconds_remaining<300).values
def L(p,z):p=np.clip(p[z],1e-4,1-1e-4);return -(y[z]*np.log(p)+(1-y[z])*np.log(1-p)).mean()
folds=[(2019,2023),(2021,2024),(2018,2022)]
sdv=X2[S<=2024].std(0)+1e-9;mu=X2[S<=2024].mean(0);Z=(X2-mu)/sdv
for C in(1,.01,.001,.0003):
    r=[]
    for f in folds:
        tr=w&(S<=2024)&~np.isin(S,f);z=w&np.isin(S,f);p=LogisticRegression(C=C,max_iter=800).fit(Z[tr],y[tr]).predict_proba(Z)[:,1];r.append([L(p,z),L(p,z&late)])
    print('dp',C,np.mean(r,0).round(4),flush=True)
tr=w&(S<=2024);c=LogisticRegression(C=.01,max_iter=3000).fit(Z[tr],y[tr]);q['w']=c.predict_proba(Z)[:,1]
h=w&(S>2024);vp=q.vegas_wp.fillna(.5).values;P=q.w.values
for n,p in(('mine',P),('nfl',vp)):
    print(n,'all',L(p,h).round(4),'late',L(p,h&late).round(4),'acc',((p>.5)==y)[h].mean().round(4),'brier',((p-y)**2)[h].mean().round(4))
b=pd.cut(q.w[h],np.arange(0,1.01,.1));t=pd.DataFrame({'p':q.w[h],'a':y[h]}).groupby(b,observed=True).agg(['mean','size']).round(3);print(t.to_string())
print('diff mean abs',abs(P-vp)[h].mean())
q.to_pickle('Q2.pkl');pickle.dump((c.coef_[0]/sdv,c.intercept_[0]-(c.coef_[0]/sdv*mu).sum()),open('wp.pkl','wb'));print(X2.shape)
# sanity: monotone in score, field, time
E,_=pickle.load(open('M.pkl','rb'));V=np.array([7,3,2,-7,-3,-2,0.]);co,ic=pickle.load(open('wp.pkl','rb'))
def wp(s,T,yl,dn,ds,spr=0,to=3,do=3,ko=0):
    n=np.broadcast_shapes(*[np.shape(np.atleast_1d(v)) for v in(s,T,yl,dn,ds,spr,to,do,ko)]);s,T,yl,dn,ds,spr,to,do,ko=[np.broadcast_to(np.asarray(v,float),n) for v in(s,T,yl,dn,ds,spr,to,do,ko)]
    hs=np.where(T>1800,T-1800,T);e=np.mean([m.predict_proba(epX(yl,dn,ds,hs,to,do)) for m in E],0)@V
    return 1/(1+np.exp(-(wpX2(s,e,T,hs,yl,dn,ds,spr,to,do,ko)@co+ic))),e
sr=np.arange(-20,21)
for T in(3500,2400,1500,600,200,60,20):
    p=wp(sr,T,60,1,10)[0];print(T,'score mono',(np.diff(p)<-.002).sum(),p[[0,6,13,17,20,23,27,34,40]].round(3))
    p=wp(-2,T,np.arange(95,1,-5),1,10)[0];print('   field',(np.diff(p)<-.004).sum(),p[[0,4,9,13,18]].round(3))
print('kneel: up 3, 1st&10, opp 40, 60s, opp TO 0/3',wp(3,60,60,1,10,do=[0,1,2,3])[0].round(3),'up1 100s',wp(1,100,60,1,10,do=[0,1,2,3])[0].round(3))
print('down 3, 30 s, opp 25, 1st',wp(-3,30,[80,50,35,25,10],1,10,to=1)[0].round(3),'tie',wp(0,30,[80,50,35,25,10],1,10,to=1)[0].round(3),'tie 3s',wp(0,3,[80,50,35,25,10],1,10,to=0)[0].round(3))
print('EP own25 1st10',wp(0,3600,75,1,10),'opp goal 1',wp(0,3000,1,1,1)[1],'4th&10 own 20',wp(0,3000,80,4,10)[1])

for l,m in(('tie',q.score_differential==0),('-3',q.score_differential==-3),('-1/-2',q.score_differential.isin([-1,-2])),('+1..3',q.score_differential.between(1,3))):
    for a,b in((0,60),(60,180),(180,400)):
        k=w&(S>2020)&m.values&q.game_seconds_remaining.between(a,b).values
        print(l,a,b,k.sum(),'won',y[k].mean().round(3),'mine',P[k].mean().round(3),'nfl',vp[k].mean().round(3))
