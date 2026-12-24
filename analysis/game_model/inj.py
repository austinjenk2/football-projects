import pandas as pd,numpy as np
from tm import *
sn=pd.concat([pd.read_csv(f'd/sn_{y}.csv') for y in range(2013,2027)]);sn['team']=sn.team.replace(REL)
P={'QB':'QB','RB':'RB','FB':'RB','HB':'RB','WR':'WR','TE':'TE','T':'OL','G':'OL','C':'OL','OL':'OL','OT':'OL','OG':'OL','DE':'DL','DT':'DL','NT':'DL','DL':'DL','EDGE':'DL','LB':'LB','OLB':'LB','ILB':'LB','MLB':'LB','CB':'DB','DB':'DB','S':'DB','FS':'DB','SS':'DB'}
sn['g']=sn.position.map(P);sn=sn[sn.g.notna()]
sn['sh']=np.where(sn.g.isin(['DL','LB','DB']),sn.defense_pct,sn.offense_pct);sn['id']=sn.pfr_player_id.fillna(sn.player)
sn['wk']=sn.season*100+sn.week;OUT={}
for (s,t),x in sn.groupby(['season','team']):
    pv=x.pivot_table(index='id',columns='wk',values='sh',aggfunc='max').sort_index(axis=1);grp=x.drop_duplicates('id').set_index('id').g.reindex(pv.index);A=pv.fillna(0).values;wk=list(pv.columns);act=pv.notna().values&(A>0)
    for j in range(1,len(wk)):
        # usual share: average over his last 4 games played within the team's last 6
        a=max(0,j-6);B=A[:,a:j];C=act[:,a:j];n=C.sum(1);u=np.where(n>0,(B*C).sum(1)/np.maximum(n,1),0);rec=C[:,::-1].argmax(1);fade=np.where(n>0,.75**rec,0)
        miss=(~act[:,j])*u*(u>.35)*fade
        OUT[(s,wk[j]%100,t)]=pd.Series(miss).groupby(grp.values).sum().to_dict()
GR=['RB','WR','TE','OL','DL','LB','DB']
def outs(col):return np.array([[OUT.get((r.season,r.week,getattr(r,col)),{}).get(k,0) for k in GR] for r in o.itertuples()])
if __name__=='__main__':
    from sklearn.linear_model import Ridge
    run.TQ={};R,_=run(.075,1/400,.6);f=feats(R);H,A=outs('home_team'),outs('away_team')
    for i,k in enumerate(GR):f['i_'+k]=A[:,i]-H[:,i]
    ok=o.result.notna()&(o.season>=2014);b=list(f.columns[:7])
    for tr,va in((ok&(o.season<=2020),ok&(o.season.between(2021,2023))),(ok&(o.season<=2023),ok&(o.season>=2024))):
        for c in(b,list(f.columns)):
            m=Ridge(20).fit(f.loc[tr,c],o.result[tr]);e=(o.result-m.predict(f[c]))[va];print(len(c),'MAE',e.abs().mean().round(3),'RMSE',np.sqrt((e**2).mean()).round(3))
        print(dict(zip(c,m.coef_.round(2))),'market',(o.result-o.spread_line)[va].abs().mean().round(3))
        ms=Ridge(20).fit(f.loc[tr,GRc:=['i_'+k for k in GR]],(o.spread_line-Ridge(1).fit(f.loc[tr,b],o.spread_line[tr]).predict(f[b]))[tr]);print('market moves for a full-time player out',dict(zip(GR,ms.coef_.round(2))))
