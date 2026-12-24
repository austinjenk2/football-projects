import pandas as pd,numpy as np
g=pd.read_csv('d/games.csv').merge(pd.read_pickle('own.pkl'),on='game_id');g=g[g.result.notna()&g.spread_line.notna()&g.own.notna()]
print('seasons',g.season.min(),g.season.max(),len(g))
g['df']=g.own-g.spread_line;g['cov']=np.sign(g.result-g.spread_line)*np.sign(g.df)
pay=lambda o:np.where(o>0,o/100,100/-o)
def sims(x,nm):
    n=x[x['cov']!=0];w=(n['cov']>0).mean() if len(n) else np.nan;print(f'{nm:28s} bets {len(n):5d} won {w:.3f} +/- {.5/np.sqrt(max(1,len(n)))*1.96:.3f}')
for lo,hi in((0,1),(1,2),(2,3),(3,4),(4,6),(6,30)):sims(g[(g.df.abs()>=lo)&(g.df.abs()<hi)],f'differ {lo}-{hi}')
for s in range(int(g.season.min()),2027):sims(g[(g.season==s)&(g.df.abs()>=3)],f'{s} differ 3+')
# winner market: my chance vs no-vig price, bet at the price
m=g[g.home_moneyline.notna()&(g.result!=0)].copy();ph=np.where(m.home_moneyline>0,100/(m.home_moneyline+100),-m.home_moneyline/(100-m.home_moneyline));pa=np.where(m.away_moneyline>0,100/(m.away_moneyline+100),-m.away_moneyline/(100-m.away_moneyline));m['mk']=ph/(ph+pa)
for nm,L in(('my rating alone',m.own),('blend 80/20',.8*m.spread_line+.2*m.own)):
    p=1/(1+np.exp(.035-.145*L))
    for t in(.03,.05,.08):
        d=p-m.mk;h=d>t;a=-d>t;r=np.r_[np.where(m.result>0,1/m.mk-1,-1)[h],np.where(m.result<0,1/(1-m.mk)-1,-1)[a]];fee=np.r_[(.07*(1-m.mk))[h],(.07*m.mk)[a]];print(nm,'gap',t,'bets',len(r),'return no fee',round(r.mean()*100,1),'+/-',round(196*r.std()/np.sqrt(len(r)),1),'after Kalshi-style fee',round((r-fee).mean()*100,1))
    y=(m.result>0);print(' error',round(-np.mean(np.log(np.where(y,p,1-p))),4),'market',round(-np.mean(np.log(np.where(y,m.mk,1-m.mk))),4))
