import pandas as pd,numpy as np,json,pickle
from sklearn.linear_model import LogisticRegression
d=pd.read_pickle('D.pkl');r=d[d.season.between(2022,2024)]
f=r[r.field_goal_result.isin(['made','missed','blocked'])&r.kick_distance.notna()];x=f.kick_distance.values;y=(f.field_goal_result=='made').astype(int)
F=lambda x:np.column_stack([x/10,np.maximum(0,x-45)/10,np.maximum(0,x-55)/10])
c=LogisticRegression(C=100,max_iter=1000).fit(F(x),y);print('FG',{k:round(c.predict_proba(F(np.array([k])))[0,1],3) for k in(20,30,40,45,50,55,60,65)}, {k:(round(y[(x>=k)&(x<k+5)].mean(),3),((x>=k)&(x<k+5)).sum()) for k in range(20,65,5)})
fg=[round(v,4) for v in [c.intercept_[0],*c.coef_[0]]]
print('FG 2025-26',{k:(round((z:=d[(d.season>=2025)&d.kick_distance.between(k,k+4.9)&d.field_goal_result.isin(['made','missed','blocked'])]).field_goal_result.eq('made').mean(),3),len(z)) for k in range(30,65,5)})
# punts: where the other team starts, yards to their goal
s=d[(d.season>=2021)&(d.season<=2024)&d.down.notna()&d.play_type.isin(['run','pass','punt','field_goal'])]
s=s.assign(nyl=s.groupby('game_id').yardline_100.shift(-1),nt=s.groupby('game_id').posteam.shift(-1),nh=s.groupby('game_id').game_half.shift(-1))
p=s[(s.play_type=='punt')&(s.nt!=s.posteam)&(s.nh==s.game_half)]
pu=[]
for a in range(35,100,5):
    z=p[p.yardline_100.between(a-3,a+7)].nyl;pu.append(np.quantile(z,[.1,.3,.5,.7,.9]).round().astype(int).tolist())
print('punt',dict(zip(range(35,100,5),pu)))
# conversions on 3rd and 4th
g=r[r.down.isin([3,4])&r.play_type.isin(['run','pass'])&(r.qb_kneel!=1)&(r.qb_spike!=1)&r.yards_gained.notna()]
dist=np.minimum(g.ydstogo,g.yardline_100).values.astype(float);yl=g.yardline_100.values.astype(float);cv=(g.yards_gained>=dist).astype(int).values;f4=(g.down==4).values*1.
G=lambda ds,yl,f4:np.column_stack([np.log(ds),ds/10,(ds==1)*1.,(yl<=20)*(20-yl)/20,(ds>=yl)*1.,(ds>=yl)*np.log(ds),f4,f4*np.log(ds)])
c=LogisticRegression(C=10,max_iter=2000).fit(G(dist,yl,f4),cv)
P=lambda ds,yl:c.predict_proba(G(np.array([ds*1.]),np.array([yl*1.]),np.array([1.])))[0,1]
print('4th conv',{k:round(P(k,50),3) for k in(1,2,3,4,5,7,10,15,20)},'goal',{k:round(P(k,k),3) for k in(1,2,3,5,8,10)});q4=f4==1
print('actual 4th',{k:(round(cv[q4&(dist==k)].mean(),3),(q4&(dist==k)).sum()) for k in(1,2,3,4,5,7,10)},'goal',{k:(round(cv[q4&(dist==k)&(yl==k)].mean(),3),(q4&(dist==k)&(yl==k)).sum()) for k in(1,2,3,4)})
co=[round(v,4) for v in [c.intercept_[0],*c.coef_[0]]]
ex=[]
for a,b in((1,1),(2,3),(4,6),(7,10),(11,30)):
    z=(g.yards_gained-dist)[(cv==1)&(dist>=a)&(dist<=b)&(yl>40)];ex.append(np.quantile(z,(np.arange(8)+.5)/8).round().astype(int).tolist())
print('past sticks',ex)
k=d[d.kickoff_attempt==1];n=d.assign(nyl=d.groupby('game_id').yardline_100.shift(-1),nd=d.groupby('game_id').down.shift(-1));n=n[(n.kickoff_attempt==1)&(n.nd==1)]
print('start after kickoff',n.groupby('season').nyl.mean().round(1).to_dict())
xp=d[d.extra_point_result.notna()].groupby('season').extra_point_result.apply(lambda v:(v=='good').mean());tp=d[d.two_point_conv_result.notna()].groupby('season').two_point_conv_result.apply(lambda v:(v=='success').mean());print(xp.round(3).to_dict(),tp.round(3).to_dict(),d.two_point_conv_result.notna().sum())
E,_=pickle.load(open('M.pkl','rb'));C,ic=pickle.load(open('wp.pkl','rb'));W=np.load('W.npy')[:,45-24:45+25]
R=lambda a:[[float(f'{v:.4g}') for v in r] for r in np.asarray(a).T.tolist()]
ep=[[[R(w),[float(f'{v:.4g}') for v in b]] for w,b in zip(m.coefs_,m.intercepts_)] for m in E]
ti=sorted(set(list(range(0,25))+list(range(25,49,2))+list(range(49,121,6))+list(range(121,361,20))+[360]));AB=[chr(i) for i in range(35,127) if chr(i) not in '\\`$<&\'"']
print(len(AB));B=len(AB);enc=lambda v:(lambda n:AB[n//B]+AB[n%B])(int(round(v*(B*B-1))))
json.dump({'ep':ep,'wp':[float(f'{v:.5g}') for v in [ic,*C]],'ti':ti,'W':''.join(enc(W[t,m]) for t in ti for m in range(49)),'AB':''.join(AB),'fg':fg,'pu':pu,'cv':co,'ex':ex},open('model.json','w'),separators=(',',':'))
import os;print(os.path.getsize('model.json'))
