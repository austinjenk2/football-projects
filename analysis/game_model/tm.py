"""Pregame team strength: decayed opponent-adjusted offense/defense, a quarterback rating, and players out."""
import pandas as pd,numpy as np,pickle
d=pd.read_pickle('D.pkl');d=d[(d.season>=2012)]
g=pd.read_csv('d/games.csv');g=g[(g.season>=2012)]
REL={'OAK':'LV','SD':'LAC','STL':'LA'}
for c in('home_team','away_team'):g[c]=g[c].replace(REL)
for c in('posteam','defteam','home_team','away_team'):d[c]=d[c].replace(REL)
p=d[((d['pass']==1)|(d.rush==1))&d.epa.notna()&d.posteam.notna()].copy();p['e']=p.epa.clip(-4.5,4.5);p['tv']=((p.interception==1)|(p.fumble_lost==1));p.loc[p.tv,'e']*=.6
w=p.groupby(['game_id','season','week','posteam','defteam']).agg(n=('e','size'),e=('e','sum')).reset_index()
q=p[p.qb_dropback==1].groupby(['game_id','posteam','passer_player_id']).agg(db=('e','size'),qe=('e','sum')).reset_index()
o=g[['game_id','season','week','game_type','home_team','away_team','home_score','away_score','result','spread_line','total_line','home_qb_id','away_qb_id','home_rest','away_rest','location','gameday','div_game']].copy()
o['t']=(pd.to_datetime(o.gameday)-pd.Timestamp('2012-01-01')).dt.days;o=o.sort_values(['t','game_id']).reset_index(drop=True)
W={(r.game_id,r.posteam):(r.n,r.e) for r in w.itertuples()};QB={}
for r in q.itertuples():QB.setdefault((r.game_id,r.posteam),[]).append((r.passer_player_id,r.db,r.qe))
# points scored too: ratings update after every game (exponential decay with between-season shrink)
def run(ko=.075,kq=1/260.,carry=.6,qprior=-.10):
    O,Df,PO,PD={}, {}, {}, {};Q={};ls={};out=[]
    for r in o.itertuples():
        for t in(r.home_team,r.away_team):
            if ls.get(t)!=r.season:
                for X in(O,Df,PO,PD):X[t]=X.get(t,0)*carry
                ls[t]=r.season
        def qv(i):
            a=Q.get(i);return qprior if a is None else (a[1]+150*qprior)/(a[0]+150)
        hq,aq=r.home_qb_id,r.away_qb_id
        # team offense rating is stored net of who was throwing: keep average QB value alongside
        out.append((O.get(r.home_team,0),Df.get(r.home_team,0),O.get(r.away_team,0),Df.get(r.away_team,0),PO.get(r.home_team,0),PD.get(r.home_team,0),PO.get(r.away_team,0),PD.get(r.away_team,0),qv(hq),qv(aq),TQ.get(r.home_team,qprior/2) if (TQ:=run.TQ) is not None else 0,TQ.get(r.away_team,qprior/2)))
        if r.result!=r.result:continue
        for t,u,pf,pa in((r.home_team,r.away_team,r.home_score,r.away_score),(r.away_team,r.home_team,r.away_score,r.home_score)):
            v=W.get((r.game_id,t))
            if v:
                x=v[1]/v[0];eo,ed=O[t],Df[u];O[t]=eo+ko*(x-(eo+ed))*1.;Df[u]=ed+ko*(x-(eo+ed))
            eo,ed=PO[t],PD[u];y_=(pf-22.8);PO[t]=eo+ko*(y_-(eo+ed));PD[u]=ed+ko*(y_-(eo+ed))
            for i,db,qe in QB.get((r.game_id,t),[]):
                a=Q.get(i,(0,0));dec=.5**(db*kq);Q[i]=(a[0]*dec+db,a[1]*dec+qe)
                if db>=10:TQ[t]=TQ.get(t,qprior/2)*.88+.12*qv(i)
    return pd.DataFrame(out,columns=['ho','hd','ao','ad','hpo','hpd','apo','apd','hq','aq','htq','atq']),dict(O=O,D=Df,PO=PO,PD=PD,Q=Q,TQ=TQ)
def feats(R):
    f=pd.DataFrame({'net':(R.ho-R.ao)+(R.ad-R.hd),'pts':(R.hpo-R.apo)+(R.apd-R.hpd)})
    f['net']=(R.ho+R.ad)-(R.ao+R.hd);f['pts']=(R.hpo+R.apd)-(R.apo+R.hpd);f['q']=R.hq-R.aq;f['qchg']=(R.hq-R.htq)-(R.aq-R.atq)
    f['hfa']=(o.location=='Home')*1.;f['hfa21']=((o.location=='Home')&(o.season>=2020))*1.;f['rest']=(o.home_rest-o.away_rest).clip(-7,7);return f
if __name__=='__main__':
    from sklearn.linear_model import Ridge
    ok=o.result.notna()&(o.season>=2014);tr=ok&(o.season<=2020);va=ok&(o.season>=2021)&(o.season<=2023)
    print('market MAE val',(o.result-o.spread_line)[va].abs().mean().round(3),'RMSE',np.sqrt(((o.result-o.spread_line)[va]**2).mean()).round(3))
    for ko in(.05,.075,.1):
        for kq in(1/200,1/400):
            for carry in(.5,.7):
                run.TQ={};R,_=run(ko,kq,carry);f=feats(R);m=Ridge(1).fit(f[tr],o.result[tr]);e=(o.result-m.predict(f))[va];print(ko,round(kq,4),carry,'MAE',e.abs().mean().round(3),'RMSE',np.sqrt((e**2).mean()).round(3),'corr w/ market',np.corrcoef(m.predict(f)[va],o.spread_line[va])[0,1].round(3))
    print(dict(zip(f.columns,m.coef_.round(2))))
