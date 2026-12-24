import pandas as pd,numpy as np,json
from sklearn.linear_model import LogisticRegression as LR
d=pd.read_pickle('D.pkl');d=d[(d.season>=2023)&(d.season_type=='REG')]
x=pd.concat([pd.read_csv(f'd/pbp_{y}.csv.gz',low_memory=False,usecols=['game_id','play_id','sack','qb_scramble','complete_pass','incomplete_pass','air_yards','qb_dropback','fumble_lost','interception']) for y in(2023,2024,2025,2026)])
d=d.merge(x[['game_id','play_id','sack','qb_scramble','complete_pass']],on=['game_id','play_id'])
n=d[d.play_type.isin(['run','pass'])&(d.qb_kneel!=1)&(d.qb_spike!=1)&d.down.notna()&d.yards_gained.notna()]
q=lambda v,k=160:np.quantile(v,(np.arange(k)+.5)/k).round(0).astype(int).tolist()+(np.sort(v)[-max(1,len(v)//(k*2))::max(1,len(v)//(k*2)//2)].astype(int).tolist()[:0])
db=n[n.qb_dropback==1];O={}
zone=lambda y:np.where(y<=10,0,np.where(y<=20,1,2))
O['comp']=[q(db[(db.complete_pass==1)&(zone(db.yardline_100)==z)].yards_gained) for z in(0,1,2)]
at=db[(db.sack!=1)&(db.qb_scramble!=1)]
O['cp']=[[round(at[(zone(at.yardline_100)==z)&(at.down.clip(upper=3)==k)&lng].complete_pass.mean(),3) for lng in(at.ydstogo<=6,at.ydstogo>6) for k in(1,2,3)] for z in(0,1,2)]
O['sack']=[round((db[db.down.clip(upper=3)==k].sack).mean(),4) for k in(1,2,3)];O['sy']=q(db[db.sack==1].yards_gained,10);O['scr']=[round((db[db.down.clip(upper=3)==k].qb_scramble).mean(),4) for k in(1,2,3)];O['scy']=q(db[db.qb_scramble==1].yards_gained,20)
O['int']=round((at.interception==1).mean(),4);O['fum']=round((n.fumble_lost==1).mean(),4)
r=n[n.qb_dropback!=1];O['run']=[q(r[m].yards_gained) for m in((r.yardline_100<=5),(r.yardline_100>5)&(r.ydstogo<=2),(r.yardline_100>5)&(r.ydstogo>2))]
T=n.game_seconds_remaining;s=n.score_differential
F=np.column_stack([n.down==1,n.down==2,n.down>=3,np.log(n.ydstogo)*(n.down==2),np.log(n.ydstogo)*(n.down>=3),n.yardline_100<=5,np.tanh(s/8)*np.exp(-T/900),np.tanh(s/14)*np.exp(-T/1800),(n.half_seconds_remaining<120)*(s<=3),(s<0)*np.exp(-T/300)]).astype(float)
m=LR(C=10,max_iter=2000,fit_intercept=False).fit(F,n.qb_dropback==1);O['pc']=m.coef_[0].round(3).tolist()
f=d[(d.down==4)&d.play_type.isin(['run','pass','punt','field_goal'])&(d.game_seconds_remaining>420)];G=lambda k:round(f[k].play_type.isin(['run','pass']).mean(),2)
O['go']=[[G((f.yardline_100>a)&(f.yardline_100<=b)&(f.ydstogo>=c)&(f.ydstogo<=e)) for c,e in((1,1),(2,3),(4,6),(7,30))] for a,b in((0,5),(5,38),(38,50),(50,65),(65,99))];print(O['go'])
gm=n.groupby(['game_id','posteam']).agg(p=('qb_dropback','sum'),n=('qb_dropback','size'));print('plays per team',gm.n.mean(),'dropbacks',gm.p.mean())
g=d.groupby('game_id').agg(r=('result','first'),sp=('spread_line','first'),tl=('total_line','first'),h=('total_home_score','max'),a=('total_away_score','max'));print('margin sd around line',(g.r-g.sp).std(),'total sd around total',(g.h+g.a-g.tl).std(),'avg',(g.h+g.a).mean()/2, 'corr',np.corrcoef(g.h,g.a)[0,1])
b=pd.concat([g.h,g.a]);print('exact margins 3,7,6',[(g.r.abs()==k).mean().round(3) for k in(3,7,6,10,1)],'overtime',(d.groupby('game_id').qtr.max()>4).mean().round(3))
json.dump(O,open('emp.json','w'),separators=(',',':'));print(len(json.dumps(O)))
