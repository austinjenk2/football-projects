# does how well a team has played so far add to the win probability?
import pandas as pd,numpy as np,statsmodels.api as sm
q=pd.read_pickle('Q.pkl')
q['hs']=np.where(q.home==1,1,-1);q['off']=q['pass'].eq(1)|q.rush.eq(1)
q['ee']=np.where(q.off,q.epa.fillna(0),0);q['ss']=np.where(q.off,q.success.fillna(0)-.44,0)
q['tv']=((q.interception==1)|(q.fumble_lost==1))*1;q['ent']=np.where(q.tv==1,0,q.ee.clip(-3,3))
q=q.sort_values(['game_id','play_id'],kind='stable')
g=q.game_id
def cum(v):x=v*q.hs;return (x.groupby(g).cumsum()-x)*q.hs   # before this play, from the offense's side
n=q.off.groupby(g).cumsum()-q.off
t=q.game_seconds_remaining/3600
z=(q.won!=.5)&(n>=30);y=(q.won==1).astype(int)
for c in('w','vegas_wp'):
    lo=np.log(q[c].clip(.005,.995)/(1-q[c].clip(.005,.995)))
    for nm,v in(('EPA',q.ee),('EPA no turnovers, clipped',q.ent),('success',q.ss)):
        x=cum(v)/(n+40)*np.sqrt(t)*(1)
        for l,s in(('2018-24',q.season<=2024),('2025-26',q.season>2024)):
            k=z&s&lo.notna();A=sm.add_constant(pd.DataFrame({'lo':lo[k],'x':x[k]}))
            r=sm.Logit(y[k],A).fit(disp=0,cov_type='cluster',cov_kwds={'groups':pd.factorize(g[k])[0]})
            r0=sm.Logit(y[k],A[['const','lo']]).fit(disp=0);print(c,nm,l,'coef',round(r.params.x,2),'z',round(r.tvalues.x,2),'sd x',round(x[k].std(),4),'ll gain',round((r.llf-r0.llf)/k.sum(),5))
