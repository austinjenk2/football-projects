"""Overtime from drives, with each season's rules."""
import pandas as pd,numpy as np,pickle
from sklearn.linear_model import LogisticRegression as LR
from feat import epX
def dX(yl,dn,ds,need):
    n=len(yl);z=np.zeros(n);X=epX(yl,dn,ds,np.full(n,900.),np.full(n,3),np.full(n,3))[:,:9];yl=np.asarray(yl,float)
    fr=1/(1+np.exp((yl-36)/4));return np.column_stack([X,fr,fr*(np.asarray(dn)==4),need==1,need==2,(need==1)*(yl/50-1),(need==2)*(yl/50-1),(need==2)*fr,(need==1)*fr,(need==2)*(np.asarray(dn)==4)])
if __name__=='__main__':
    d=pd.read_pickle('D.pkl');k=d.down.notna()&d.yardline_100.between(1,99)&(d.season>=2012)&(d.season<=2024)&d.play_type.isin(['run','pass','punt','field_goal'])&(d.qtr.isin([2,3,4,5]))
    x=d[d.posteam.notna()&(d.season>=2012)&(d.season<=2024)];g=x.groupby(['game_id','fixed_drive']);R=pd.DataFrame({'td':g.apply(lambda v:((v.touchdown==1)&(v.td_team==v.posteam)).any()),'fg':g.field_goal_result.apply(lambda v:(v=='made').any()),'dt':g.apply(lambda v:((v.touchdown==1)&(v.td_team==v.defteam)).any()),'end':g.game_seconds_remaining.min()})
    q=d[k].join(R,on=['game_id','fixed_drive']);T=q.game_seconds_remaining;s=q.score_differential
    need=np.where((q.qtr==4)&T.between(100,500)&s.between(-3,-1),1,np.where((q.qtr==4)&T.between(100,500)&s.between(-8,-4),2,np.where((q.qtr==3)|((q.qtr==4)&(T>500)&s.between(-8,8))|((q.qtr==2)&(q.half_seconds_remaining>300)),0,-1)))
    u=need>=0;q=q[u];need=need[u];y=np.where(q.td,0,np.where(q.fg,1,np.where(q.dt,3,2)))
    m=LR(C=1,max_iter=2000).fit(dX(q.yardline_100.values,q.down.values,q.ydstogo.clip(upper=q.yardline_100).values,need),y);print(np.bincount(y),len(q))
    for nd in(0,1,2):print(nd,m.predict_proba(dX(np.array([70,45,25,70]),np.array([1,1,1,4]),np.array([10,10,10,10]),np.full(4,nd))).round(3).tolist())
    rem=(q.game_seconds_remaining-q.end).clip(0,500);sc=np.isin(y,[0,1])
    A=np.column_stack([np.ones(len(q)),q.yardline_100/50-1,q.down==3,q.down==4]);dur=[np.linalg.lstsq(A[z],rem[z],rcond=None)[0] for z in(sc,~sc)];print('seconds left in drive',[v.round(1).tolist() for v in dur])
    pickle.dump((m.coef_,m.intercept_,dur),open('ot.pkl','wb'))
C,I,DUR=(pickle.load(open('ot.pkl','rb')) if __name__!='__main__' or True else None)
def P(yl,dn,ds,need):
    z=dX(np.array([yl]),np.array([dn]),np.array([min(ds,yl)]),np.array([need]))@C.T+I;z=np.exp(z-z.max());return (z/z.sum())[0]
def D(yl,dn,sc):a=DUR[0 if sc else 1];return max(8,a[0]+a[1]*(yl/50-1)+a[2]*(dn==3)+a[3]*(dn==4))
QS=[.35,.7,1.05,1.6]
class OT:
    def __init__(s,both,L):
        s.both,s.L=both,L;s.N=L//10;p0=P(69,1,10,0);p3=P(69,1,10,1);p7=P(69,1,10,2);ds,dn=D(69,1,1),D(69,1,0);s.sd=np.full(s.N+1,.5);s.t3=np.zeros(s.N+1);s.t7=np.zeros(s.N+1);s.f=np.full(s.N+1,.5)
        for t in range(1,s.N+1):
            q=lambda x:np.mean([1 if False else x(t-int(np.ceil(m/10))) for m in s._d]) ;A=s.sd
            s._d=[ds*k for k in QS];sc=np.mean([t*10>m for m in s._d]);s._d=[dn*k for k in QS]
            s.sd[t]=s.sdv(p0,ds,dn,t);s.t3[t]=s.trail(p3,3,ds,dn,t);s.t7[t]=s.trail(p7,7,ds,dn,t);s.f[t]=s.first(p0,ds,dn,t)
    def g(s,a,t):return a[max(0,t)] if t<len(a) else a[-1]
    def mix(s,t,d,fn,late):# average over how long the drive takes; late = value if time runs out first
        r=0
        for k in QS:
            u=t-d*k/10
            r+=late if u<=0 else fn(u)
        return r/4
    def ip(s,a,u):i=int(np.floor(u));j=min(i+1,s.N);return a[min(i,s.N)]*(1-(u-i))+a[j]*(u-i)
    def sdv(s,p,ds,dn,t):return (p[0]+p[1])*s.mix(t,ds,lambda u:1,.62)+p[2]*s.mix(t,dn,lambda u:1-s.ip(s.sd,u),.5)
    def trail(s,p,m,ds,dn,t):
        if m==3:return p[0]*s.mix(t,ds,lambda u:1,.35)+p[1]*s.mix(t,ds,lambda u:1-s.ip(s.sd,u),.3)
        return p[0]*s.mix(t,ds,lambda u:max(.48,.945*(1-s.ip(s.sd,u))),.3)
    def first(s,p,ds,dn,t):
        td=(lambda u:1-s.ip(s.t7,u)) if s.both else (lambda u:1.)
        return p[0]*s.mix(t,ds,td,.8)+p[1]*s.mix(t,ds,lambda u:1-s.ip(s.t3,u),.6)+p[2]*s.mix(t,dn,lambda u:1-s.ip(s.sd,u),.5)
    def wp(s,stage,m,T,yl,dn,d,spr):
        """stage 1 first possession, 2 second (m = margin for the team with the ball), 3 sudden death"""
        t=T/10;a,b=D(yl,dn,1),D(yl,dn,0)
        if stage==1 and m==0:v=s.first(P(yl,dn,d,0),a,b,t)
        elif m==0:v=s.sdv(P(yl,dn,d,0),a,b,t)
        elif m<0:v=s.trail(P(yl,dn,d,1 if m>=-3 else 2),3 if m>=-3 else 7,a,b,t)
        else:v=.99
        v=min(max(v,.003),.997);z=np.log(v/(1-v))+.045*spr*np.sqrt(T/s.L);return 1/(1+np.exp(-z))
if __name__=='__main__':
    d=pd.read_pickle('D.pkl');x=d[(d.qtr>=5)&d.down.notna()&d.vegas_wp.notna()&d.play_type.isin(['run','pass','punt','field_goal','no_play'])].copy();x['pos']=x.groupby('game_id').fixed_drive.transform(lambda v:pd.factorize(v)[0]+1);mm={}
    r=[]
    for v in x.itertuples():
        po=v.season_type!='REG';both=(v.season>=2025)or(po and v.season>=2022);L=900 if po or v.season<2017 else 600
        if v.season<2012:r.append(np.nan);continue
        if (both,L) not in mm:mm[(both,L)]=OT(both,L)
        r.append(mm[(both,L)].wp(min(3,v.pos),v.score_differential,max(1,v.quarter_seconds_remaining),v.yardline_100,int(v.down),v.ydstogo,v.spr))
    x['o']=r;x=x[x.o.notna()];ll=lambda p,o:-(o*np.log(np.clip(p,1e-3,1-1e-3))+(1-o)*np.log(1-np.clip(p,1e-3,1-1e-3))).mean()
    for a,b in((2012,2024),(2025,2026)):
        k=x[x.season.between(a,b)];print(a,b,len(k),k.game_id.nunique(),'LL mine',ll(k.o,k.won).round(4),'public',ll(k.vegas_wp,k.won).round(4),'coin flip',ll(k.o*0+.5,k.won).round(4),'corr',k.o.corr(k.vegas_wp).round(3))
    for key,m in mm.items():print(key,'team that gets it first',round(m.f[-1],3),'sudden death',round(m.sd[-1],3),'down 3',round(m.t3[-5],3),'down 7',round(m.t7[-5],3))
