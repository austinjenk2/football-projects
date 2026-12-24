from stf import *
import pickle,statsmodels.api as sm
NX=np.load('NX.npy');m=pickle.load(open('net.pkl','rb'));p=sg(2*m.predict(NX));te=np.load('teach.npy');g=pd.factorize(q.game_id)[0]
old=pd.read_pickle('Q2.pkl')[['game_id','play_id','w']];o=q[['game_id','play_id']].merge(old,on=['game_id','play_id'],how='left').w.values
print('public (LL, accuracy, brier) and mine on 2025-26, never used for training or choices of this version')
for n,k in(('2025-26',w&(S>=2025)),('2025',w&(S==2025)),('2026',w&(S==2026)),('late',w&(S>=2025)&late),('big favorites',w&(S>=2025)&big),('Q1-Q3',w&(S>=2025)&(T>900))):
    f=lambda v:(round(L(v,k),4),round(((v>.5)==y)[k].mean()*100,2),round(((v-y)**2)[k].mean(),4))
    a=lambda v:-(y*np.log(np.clip(v,1e-4,1-1e-4))+(1-y)*np.log(1-np.clip(v,1e-4,1-1e-4)))
    df=(a(p)-a(pub))[k];G_=np.bincount(g[k],df);N=np.bincount(g[k]);G_,N=G_[N>0],N[N>0];r_=G_.sum()/N.sum();se=np.sqrt(((G_-r_*N)**2).sum())/N.sum()
    print(n,k.sum(),'public',f(pub),'mine',f(p),'full version',f(te),'last night',round(L(np.nan_to_num(o,nan=.5),k),4),'diff e-4',round(r_*1e4,1),'se',round(se*1e4,1))
k=w&(S>=2025);print('calibration slope public',LR(C=1e4).fit(lg(pub[k]).reshape(-1,1),y[k]).coef_[0][0].round(3),'mine',LR(C=1e4).fit(lg(p[k]).reshape(-1,1),y[k]).coef_[0][0].round(3))
for a in range(0,10):
    j=k&(p>=a/10)&(p<(a+1)/10);i=k&(pub>=a/10)&(pub<(a+1)/10);print(a*10,'mine said',(p[j].mean()*100).round(1),'won',(y[j].mean()*100).round(1),'| public said',(pub[i].mean()*100).round(1),'won',(y[i].mean()*100).round(1),j.sum())
