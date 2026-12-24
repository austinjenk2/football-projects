import pandas as pd,numpy as np,pickle
from sklearn.linear_model import Ridge
P=pd.concat([pd.read_csv(f'd/ps_{y}.csv',low_memory=False) for y in range(2021,2027)],ignore_index=True)
P=P[P.position.isin(['QB','RB','FB','WR','TE','HB'])|(P.carries.fillna(0)+P.targets.fillna(0)+P.attempts.fillna(0)>0)]
U=['attempts','completions','passing_yards','passing_tds','passing_interceptions','sacks_suffered','carries','rushing_yards','rushing_tds','targets','receptions','receiving_yards','receiving_tds']
P[U]=P[U].fillna(0);P['k']=P.season*30+P.week
g=pd.read_csv('d/games.csv');g=g[g.season>=2021]
L=pd.concat([g.assign(team=g.home_team,opp=g.away_team,spr=g.spread_line,hm=1,pts=g.home_score),g.assign(team=g.away_team,opp=g.home_team,spr=-g.spread_line,hm=0,pts=g.away_score)])[['game_id','season','week','team','opp','spr','total_line','hm','pts']]
L['imp']=L.total_line/2+L.spr/2
tm=P.groupby(['season','week','team'])[U].sum().reset_index();T=L.merge(tm,on=['season','week','team'],how='left').sort_values(['season','week']);T['k']=T.season*30+T.week
TM={t:x for t,x in T[T.attempts.notna()].groupby('team')};PL={t:x for t,x in P.groupby('player_id')}
def wavg(x,k,hl,cols):
    w=.5**((k-x.k.values)/hl);return (x[cols].values*w[:,None]).sum(0),w.sum()
LG=T[T.season>=2023][U].mean()
def team_vol(t,o,k):
    a=TM[t];a=a[(a.k<k)&(a.k>=k-30)];b=T[(T.opp==t)&(T.k<k)&(T.k>=k-30)&T.attempts.notna()];b=T[(T.opp==o)&(T.k<k)&(T.k>=k-30)&T.attempts.notna()]
    r=[]
    for x in(a,b):
        s,n=wavg(x,k,10,['attempts','carries','passing_yards','rushing_yards','receptions','sacks_suffered']);z=(s+4*LG[['attempts','carries','passing_yards','rushing_yards','receptions','sacks_suffered']].values)/(n+4);r+=[z[0],z[1],z[2]/z[0],z[3]/z[1],z[4]/z[0],z[5]/z[0]]
    return r
def usage(pid,t,k,hl=5):
    x=PL.get(pid)
    if x is None:return None
    x=x[(x.k<k)&(x.k>=k-34)]
    if not len(x):return None
    q=x.merge(T[['season','week','team','attempts','carries']].rename(columns={'attempts':'ta','carries':'tc'}),on=['season','week','team'],how='left').fillna({'ta':33,'tc':26});w=.5**((k-q.k.values)/hl)*np.where(q.team==t,1,.4)
    f=lambda c:(q[c].values*w).sum();e=.5**((k-q.k.values)/20);h=lambda c:(q[c].values*e).sum()
    return dict(ts=f('targets')/max(1,f('ta')),cs=f('carries')/max(1,f('tc')),n=w.sum(),tg=h('targets'),rc=h('receptions'),ry=h('receiving_yards'),rt=h('receiving_tds'),ca=h('carries'),cy=h('rushing_yards'),ct=h('rushing_tds'),pa=h('attempts'),pc=h('completions'),py=h('passing_yards'),pt=h('passing_tds'),pi=h('passing_interceptions'),sk=h('sacks_suffered'),gp=len(q),last=q.k.max(),as_=f('attempts')/max(1,f('ta')))
PRI={'WR':(7.9,.63,.045),'TE':(7.1,.70,.05),'RB':(5.9,.77,.03),'QB':(6,.7,.03)}
def players(t,k,act):
    R=[]
    for pid,nm,pos in act:
        u=usage(pid,t,k);pos={'FB':'RB','HB':'RB'}.get(pos,pos)
        if u is None or pos not in PRI:continue
        a=PRI[pos];n=u['tg'];ypt=(u['ry']+45*a[0])/(n+45);cr=(u['rc']+35*a[1])/(n+35);ypc=(u['cy']+80*(4.3 if pos!='QB' else 4.6))/(u['ca']+80);tdt=(u['rt']+60*a[2])/(n+60);tdc=(u['ct']+70*(.03 if pos!='QB' else .06))/(u['ca']+70)
        sh=u['n']/(u['n']+.25);R.append(dict(id=pid,nm=nm,pos=pos,ts=u['ts']*sh,cs=u['cs']*sh,ypt=ypt,cr=cr,ypc=ypc,tdt=tdt,tdc=tdc,u=u))
    # work left behind by missing players goes mostly to the same position
    S=pd.DataFrame(R)
    if not len(S):return S
    for c in('ts','cs'):
        miss=max(0,.97-S[c].sum());ex=S[c]**.8*(S.pos!='QB' if c=='ts' else S.pos.isin(['RB']));S[c]=S[c]+(miss*ex/ex.sum() if ex.sum()>0 and miss>0 else 0);S[c]/=max(1,S[c].sum())
    return S
def fitvol(kmax):
    X,Y1,Y2=[],[],[]
    z=T[(T.k<kmax)&(T.season>=2022)&T.attempts.notna()&T.imp.notna()]
    for r in z.sample(min(900,len(z)),random_state=1).itertuples():X.append(team_vol(r.team,r.opp,r.k)+[r.spr,r.total_line]);Y1.append([r.attempts,r.carries]);Y2.append([r.passing_yards/max(1,r.attempts),r.rushing_yards/max(1,r.carries)])
    X=np.array(X);mu,sd=X.mean(0),X.std(0);return mu,sd,Ridge(60).fit((X-mu)/sd,Y1),Ridge(150).fit((X-mu)/sd,Y2)
def vol(m,t,o,k,spr,tot):x=(np.array([team_vol(t,o,k)+[spr,tot]])-m[0])/m[1];return m[2].predict(x)[0],m[3].predict(x)[0]
if __name__=='__main__':
    M=fitvol(2024*30+1);V=[]
    for r in T[(T.k>=2024*30+5)&T.attempts.notna()].itertuples():
        A=P[(P.season==r.season)&(P.week==r.week)&(P.team==r.team)];S=players(r.team,r.k,list(zip(A.player_id,A.player_display_name,A.position)))
        if not len(S):continue
        (pa,ca),(ya,yc)=vol(M,r.team,r.opp,r.k,r.spr,r.total_line);act=A.set_index('player_id')
        yf=ya/(S.ts*S.ypt).sum()*S.ts.sum();cf=yc/max(.1,(S.cs*S.ypc).sum())*S.cs.sum()
        for s_ in S.itertuples():
            a=act.loc[s_.id];x=PL[s_.id];x=x[(x.k<r.k)&(x.k>=r.k-34)].tail(5)
            V.append((s_.pos,s_.ts*pa,a.targets,x.targets.mean(),s_.ts*pa*s_.ypt*yf,a.receiving_yards,x.receiving_yards.mean(),s_.cs*ca*s_.ypc*cf,a.rushing_yards,x.rushing_yards.mean(),s_.u['as_'],pa*ya,a.passing_yards,x.passing_yards.mean(),a.attempts))
    V=pd.DataFrame(V,columns='pos ptg tg btg pry ry bry pcy cy bcy as_ ppy py bpy att'.split());V.to_pickle('V.pkl')
    e=lambda a,b,k:round((V[a]-V[b])[k].abs().mean(),2)
    k=(V.bry>=20);print('receiving yards',k.sum(),'mine',e('pry','ry',k),'last 5 games avg',e('bry','ry',k),'corr',V.pry[k].corr(V.ry[k]).round(3),V.bry[k].corr(V.ry[k]).round(3),'bias',(V.pry-V.ry)[k].mean().round(2))
    k=(V.bcy>=20)&(V.pos=='RB');print('rushing yards',k.sum(),'mine',e('pcy','cy',k),'avg',e('bcy','cy',k),'corr',V.pcy[k].corr(V.cy[k]).round(3),V.bcy[k].corr(V.cy[k]).round(3),'bias',(V.pcy-V.cy)[k].mean().round(2))
    k=(V.pos=='QB')&(V.att>=15);print('passing yards',k.sum(),'mine',e('ppy','py',k),'avg',e('bpy','py',k),'corr',V.ppy[k].corr(V.py[k]).round(3),V.bpy[k].corr(V.py[k]).round(3),'bias',(V.ppy-V.py)[k].mean().round(2))
