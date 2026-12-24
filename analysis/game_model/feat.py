import numpy as np,pandas as pd
STEPS=[x for a in(.5,1.5,2.5,3.5,5.5,6.5,7.5,8.5,10.5,11.5,14.5,16.5) for x in(a,-a)]
def oh(dn):return np.stack([(dn==i)*1. for i in (1,2,3,4)],1)
def epX(yl,dn,ds,hs,to,do):
    yl,dn,ds,hs=[np.asarray(a,float) for a in(yl,dn,ds,hs)];ds=np.minimum(ds,yl)
    h=hs/1800
    return np.column_stack([yl/50-1,np.log(yl)/2-1.5,oh(dn),np.log(ds)/1.5-1,ds/10-.8,(ds>=yl)*1.,h*2-1,np.exp(-hs/120),np.exp(-hs/30),np.asarray(to)/3,np.asarray(do)/3,np.exp(-hs/120)*(yl/50-1)])
def wpX(s,ep,T,hs,yl,dn,ds,spr,to,do,ko):
    s,ep,T,hs,yl,dn,ds,spr,to,do,ko=[np.asarray(a,float) for a in(s,ep,T,hs,yl,dn,ds,spr,to,do,ko)];ds=np.minimum(ds,yl)
    t=T/3600;r=np.sqrt(t);k=np.sqrt(t+.004);e=np.exp(-T/200)
    q=lambda x:np.tanh(x/2)*2
    n=5-dn;burn=6*n+37*np.maximum(0,n-1-to*0-do);kz=np.tanh((T-burn)/45);e2=np.exp(-T/60)
    st=[np.tanh((s-a)*2)*np.exp(-T/c) for a in STEPS for c in (150,900)]
    return np.column_stack(st+[s/10,q(s/13/k),q((s+ep)/13/k),q((s+ep+spr*t)/13/k),ep/3-.5,t*2-1,r*2-1,np.exp(-hs/120),e,e*np.tanh(s/2),e*np.tanh((s+3)/2),e*np.tanh((s-3)/2),e*np.tanh((s+7.5)/2),e*np.tanh((s-7.5)/2),yl/50-1,oh(dn),np.log(ds)/1.5-1,spr/7,spr*r/7,to/3,do/3,e*to/3*np.sign(s),e*do/3*np.sign(s),e*(yl/50-1),ko,ko*r,e*(s>0)*kz,e2*(s>0),e2*np.tanh(s/2),e2*(s<-3),e2*(s<0)*(yl/50-1),e2*(s==0)*(yl/50-1),e*do/3*(s>0)*kz])
W=np.load('W.npy')[::1]
def dpv(s,T):
    s=np.clip(np.asarray(s,float),-24,24)+45;T=np.clip(np.asarray(T,float),0,1800)/5
    a=np.floor(s).astype(int);b=np.minimum(a+1,90);u=s-a;c=np.floor(T).astype(int);e=np.minimum(c+1,360);v=T-c
    return (1-v)*((1-u)*W[c,a]+u*W[c,b])+v*((1-u)*W[e,a]+u*W[e,b])
lgt=lambda p:np.log(np.clip(p,.004,.996)/(1-np.clip(p,.004,.996)))
def wpX2(s,ep,T,hs,yl,dn,ds,spr,to,do,ko):
    s,ep,T=[np.asarray(a,float) for a in(s,ep,T)]
    X=wpX(s,ep,T,hs,yl,dn,ds,spr,to,do,ko)[:,len(STEPS)*2:]
    a=lgt(dpv(s,T));b=lgt(dpv(s+ep-1.3,T));e=np.exp(-T/300)
    yl=np.asarray(yl,float);E=np.exp(-T/200);e2=np.exp(-T/60);fr=1/(1+np.exp((yl-38)/5));z=(s==0)*1.;t3=(s==-3)*1.;u=((s==-1)|(s==-2))*1.
    return np.column_stack([a,b,a*e,b*e,X,E*z,e2*z,E*t3,e2*t3,e2*z*fr,e2*t3*fr,e2*u*fr,E*u,E*((s>3)&(s<=8))*fr,E*((s>0)&(s<=3))*fr,E*((s>3)&(s<=8)),np.exp(-T/600)*((s>3)&(s<=6))*fr])
