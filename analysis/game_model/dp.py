import pandas as pd,numpy as np,pickle
d=pd.read_pickle('D.pkl');d=d[(d.season<=2024)&d.fixed_drive.notna()] if 'fixed_drive' in d else d
s=d[d.down.notna()&d.posteam.notna()&d.game_half.eq('Half2')&d.play_type.isin(['run','pass','punt','field_goal','qb_kneel','qb_spike'])]
g=s.groupby(['game_id','fixed_drive'])
a=g.first();b=g.last()
D=pd.DataFrame({'s':a.score_differential,'T':a.game_seconds_remaining,'yl':a.yardline_100,'team':a.posteam})
D['td']=g.apply(lambda x:((x.touchdown==1)&(x.td_team==x.posteam)).any()) ;D['fg']=g.field_goal_result.apply(lambda x:(x=='made').any());D['otd']=g.apply(lambda x:((x.touchdown==1)&(x.td_team==x.defteam)).any())
D=D.reset_index();D['nT']=D.groupby('game_id')['T'].shift(-1).fillna(0);D['dur']=(D['T']-D.nT).clip(1)
D=D[(D['T']>0)]
MB=[-99,-16.5,-8.5,-3.5,-.5,.5,3.5,8.5,16.5,99];TB=[0,30,60,120,240,480,900,1801]
D['mb']=pd.cut(D.s,MB,labels=False);D['tb']=pd.cut(D['T'],TB,labels=False)
print(len(D),D[['td','fg','otd']].mean().round(3).to_dict(),'start',D.yl.median(),D.dur.median())
P=np.zeros((9,7,3));Q=np.zeros((9,7,2,9))
base=D[['td','fg','otd']].mean().values
qs=(np.arange(9)+.5)/9
for t in range(7):
    pt=D[D.tb==t];
    for m in range(9):
        c=pt[pt.mb==m];pr=pt[['td','fg','otd']].mean().values;n=len(c)
        P[m,t]=(c[['td','fg','otd']].sum().values+15*pr)/(n+15)
        for sc in(0,1):
            z=c[(c.td|c.fg)==bool(sc)].dur
            if len(z)<15:z=pt[(pt.td|pt.fg)==bool(sc)].dur
            Q[m,t,sc]=np.quantile(z,qs)
print((P[:,:,0]*100).round(0));print((P[:,:,1]*100).round(0))
XP,TP=.945,.48
G=5;NT=361;M=45;ms=np.arange(-M,M+1)
W=np.zeros((NT,2*M+1)) # W[t,m]: team receiving with margin m and t*5 s left
fin=np.where(ms>0,1,np.where(ms<0,0,.5));W[0]=fin
def val(t,m):m=np.clip(m,-M,M);return W[t,m+M]
def after(t,m): # margin m for scoring team right after a TD (before the try); opponent then receives
    f=lambda k:1-val(t,-(m+k));return max(XP*f(1)+(1-XP)*f(0),TP*f(2)+(1-TP)*f(0))
for t in range(1,NT):
    T=t*G;tb=np.searchsorted(TB,T)-1
    for m in ms:
        mb=np.searchsorted(MB,m)-1;p=P[mb,tb];r=0
        def e(fn,sc):
            v=0
            for x in Q[mb,tb,sc]:
                nt=int(max(0,min(t-1,round((T-x)/G))));v+=fn(nt)
            return v/9
        r+=p[0]*e(lambda u:after(u,m+6),1)+p[1]*e(lambda u:1-val(u,-(m+3)),1)+p[2]*e(lambda u:1-after(u,-m+6) if u>0 else fin[np.clip(m-6,-M,M)+M],0)+(1-p.sum())*e(lambda u:1-val(u,-m),0)
        W[t,m+M]=r
W=np.maximum.accumulate(W,1);np.save('W.npy',W)
for T in(1500,900,480,240,120,60):
    print(T,{int(m):round(float(1-W[T//G,-m+M]),3) for m in range(-15,16)})
print('two-point edge (go minus kick) by margin after the TD')
R=[]
for T in(1800,900,600,480,300,180,120,60):
    f=lambda k,m:1-W[T//G,-(m+k)+M];print(T,{m:round(100*float((TP*f(2,m)+(1-TP)*f(0,m))-(XP*f(1,m)+(1-XP)*f(0,m))),1) for m in range(-15,13)})
