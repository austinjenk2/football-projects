from wp5f import *
import pandas as pd
ow=pd.read_pickle('own.pkl').set_index('game_id').own;own=q.game_id.map(ow).values;own=np.where(hm>0,own,-own);own=np.where(np.isnan(own),spr,own)
t_=t;z=w&(S<=2020)
def ex(b):
    sx=np.sign(b);return {'scale':[b*r,np.tanh(b/2),b*t_],'qb':[qo*r,qd*r,qo*t_,qd*t_,qo*np.tanh(s/7)*r,qd*np.tanh(s/7)*r],'total':[b*tot,b*tot*r,spr/7*tot*r],'own':[(own-spr)/7*r],'home':[hm*r,hm*spr/7*r]}
def st(b,keys,lam=1e-5,k=z):
    E=ex(b);X=np.column_stack([b]+sum([E[i] for i in keys],[])).astype(np.float32);M=newton(X,y.astype(float),k,lam);return pred(X,M),M
if __name__=='__main__':
    C=np.load('copy.npy');R1=np.load('s1.npy');N=np.load('nb.npy')
    for nm,b0 in(('copy',C),('net',N),('copy+results',sg(.75*lg(C)+.25*lg(R1))),('net+results',sg(.75*lg(N)+.25*lg(R1)))):
        cmp(nm,b0)
        for ks in(['qb'],['total'],['own'],['qb','total'],['qb','total','own']):cmp('   + '+','.join(ks),st(lg(b0),ks)[0])
    p,M=st(lg(C),['qb','total']);print(M[0].round(3))
