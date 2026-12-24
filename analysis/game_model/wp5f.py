from wp2f import *
from sklearn.ensemble import HistGradientBoostingRegressor as HR
va=w&(S>=2021)&(S<=2024);y2=q.won.values.astype(float);pub=np.where(q.vegas_wp.isna(),y2,nf);has=q.vegas_wp.notna().values
hm=(q.home.values-.5).astype(np.float32);g=pd.factorize(q.game_id)[0]
def cmp(n,p):
    out=[]
    for k in(va,w&(S>=2022)&(S<=2024)):
        a=-(y*np.log(np.clip(p,1e-4,1-1e-4))+(1-y)*np.log(1-np.clip(p,1e-4,1-1e-4)))+(y*np.log(np.clip(pub,1e-4,1-1e-4))+(1-y)*np.log(1-np.clip(pub,1e-4,1-1e-4)))
        G=np.bincount(g[k],a[k]);N=np.bincount(g[k]);G,N=G[N>0],N[N>0];r_=G.sum()/N.sum();se=np.sqrt(((G-r_*N)**2).sum())/N.sum();out.append(f'{L(p,k):.4f} vs public {r_*1e4:+.1f}e-4 (se {se*1e4:.1f})')
    print(f'{n:34s}'+' | '.join(out),f'late {L(p,va&late):.4f} fav {L(p,va&big):.4f} slope {LR(C=1e4).fit(lg(p[va]).reshape(-1,1),y[va]).coef_[0][0]:.3f} gap {100*np.abs(p-pub)[va].mean():.2f}',flush=True)
if __name__=='__main__':
    allr=S<=2020
    HX=np.column_stack([(b*f).astype(np.float32) for b in B.T for f in(hm,hm*spr/7)])
    X=np.column_stack([vc(True,True),HX]).astype(np.float32);np.save('X.npy',X)
    for a in(1,.5,.25,0):
        p=pred(X,newton(X,a*y2+(1-a)*pub,allr,1e-5));cmp(f'smooth, {a:.0%} results',p);np.save(f's{a}.npy',p)
    b1=((s+e*.9+spr*t)/13/sd).astype(np.float32);D1=lgt(dpv(s+e-1.3,T)).astype(np.float32)
    G=np.column_stack([s,T,hs,b1,D1,s/13/sd,spr,spr*t,yl,dn,ds,e,q.posteam_timeouts_remaining,q.defteam_timeouts_remaining,ko,hm]).astype(np.float32);z=has&(S<=2020)
    p=sg(np.mean([HR(max_iter=700,learning_rate=.08,max_leaf_nodes=63,min_samples_leaf=60,l2_regularization=1,random_state=i).fit(G[z],lg(pub)[z]).predict(G) for i in(1,2)],0));cmp('flexible copy',p);np.save('copy.npy',p)
