import pandas as pd,numpy as np,warnings,time;warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression as LR
from sklearn.ensemble import HistGradientBoostingClassifier as H
from feat import *
from fitlib import *
q=pd.read_pickle('Q.pkl');S=q.season.values;w=(q.won!=.5).values;y=(q.won==1).values.astype(int)
s=q.score_differential.values.astype(float);T=q.game_seconds_remaining.values.astype(float);hs=q.half_seconds_remaining.values.astype(float);e=q.e2.values;spr=q.spr.values.astype(float)
yl=q.yardline_100.values.astype(float);dn=q.down.values;ds=np.minimum(q.ydstogo.values,yl).astype(float);to=q.posteam_timeouts_remaining.values/3;do=q.defteam_timeouts_remaining.values/3;ko=q.ko2.values.astype(float);tot=(q.total_line.values-44)/10;qo,qd=q.qo.values,q.qd.values
X0=wpX2(s,e,T,hs,yl,dn,ds,spr,q.posteam_timeouts_remaining,q.defteam_timeouts_remaining,ko)
t=T/3600;r=np.sqrt(t)
def basis(cs=(0,.12,.25,.4,.55,.7,.85,1.),w0=.12):
    return np.column_stack([np.exp(-((r-c)/w0)**2/2) for c in cs])
B=basis();B=(B/B.sum(1,keepdims=True)).astype(np.float32)
sd=np.sqrt(t+.004);X0=X0.astype(np.float32)
def vc(tot_on=True,q_on=True):
    b1=(s+e*.9+spr*t)/13/sd;f=[np.tanh(b1/2)*2,np.tanh(b1),np.tanh(s/13/sd/2)*2,lgt(dpv(s+e-1.3,T)),spr/7,np.tanh(spr/7),e/3,ko-.5,to,do,(dn==4)*1.,(dn==3)*1.,np.log(ds)/2-1]
    if tot_on:f+=[b1*tot,spr/7*tot]
    F=np.column_stack([(b*g).astype(np.float32) for g in B.T for b in f])
    ex=[X0]+([np.column_stack([qo*r,qd*r,qo*spr/7*t,qd*spr/7*t,qo*np.tanh(s/7)*r,qd*np.tanh(s/7)*r]).astype(np.float32)] if q_on else [])
    return np.column_stack([F]+ex)
def L(p,z):p=np.clip(p[z],1e-4,1-1e-4);return -(y[z]*np.log(p)+(1-y[z])*np.log(1-p)).mean()
lg=lambda p:np.log(np.clip(p,1e-4,1-1e-4)/(1-np.clip(p,1e-4,1-1e-4)));sg=lambda z:1/(1+np.exp(-z))
nf=q.vegas_wp.fillna(.5).values;late=T<300;big=np.abs(spr)>=7
sp=[('21-24',w&(S<=2020),w&(S>=2021)&(S<=2024)),('14-17',w&((S<=2013)|((S>=2018)&(S<=2020))),w&(S>=2014)&(S<=2017))]
def rep(n,ps):print(f'{n:28s}'+' | '.join(f'{L(p,v):.4f} late {L(p,v&late):.4f} fav {L(p,v&big):.4f} sl {LR(C=1e4).fit(lg(p[v]).reshape(-1,1),y[v]).coef_[0][0]:.3f}' for p,(_,_,v) in zip(ps,sp)),flush=True)
def lo(XX,k,C):return pred(XX,newton(XX,y,k,C))
if __name__=='__main__':
    rep('public',[nf,nf]);rep('old form',[lo(X0,k,1e-4) for _,k,_ in sp])
    for nm,XX in(('varying',vc(False,False)),('varying+total',vc(True,False)),):
        for C in(1e-5,1e-4,1e-3):rep(nm+f' {C}',[lo(XX,k,C) for _,k,_ in sp])
