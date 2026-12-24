from wp5f import *
from sklearn.neural_network import MLPRegressor
import pickle,time
def nnX():
    kk=np.sqrt(t+.004);b1=(s+e*.9+spr*t)/13/kk;D0=lgt(dpv(s,T));D1=lgt(dpv(s+e-1.3,T));E1=np.exp(-T/200);E2=np.exp(-T/60);n=5-dn;burn=6*n+37*np.maximum(0,n-1-do*3)
    return np.column_stack([s/10,np.tanh(b1/2)*2,np.tanh(s/13/kk/2)*2,D0/2,D1/2,spr/7,spr*r/7,e/3-.5,t*2-1,r*2-1,np.exp(-hs/120),np.exp(-hs/30),E1,E2,yl/50-1,np.log(yl)/2-1.5,(dn==1)*1.,(dn==2)*1.,(dn==3)*1.,(dn==4)*1.,np.log(ds)/1.5-1,to*2-1,do*2-1,ko*2-.5,hm*2,np.tanh((T-burn)/45)*(s>0)*E1*3,E1*np.tanh(s/2),E1*np.tanh((s+3.5)*1.5),E1*np.tanh((s-3.5)*1.5),E1*np.tanh((s+8.5)*1.5),E1*np.tanh((s-8.5)*1.5),E1*(s==0)*2,1/(1+np.exp((yl-38)/5))*E1*3]).astype(np.float32)
if __name__=='__main__':
    N=nnX();np.save('N.npy',N);z=has&(S<=2020);Y=np.clip(lg(pub),-6,6)/2;t0=time.time()
    for hid,ep,name in(((48,32),30,'a'),((64,48),30,'b')):
        m=MLPRegressor(hidden_layer_sizes=hid,activation='tanh',alpha=1e-6,batch_size=512,learning_rate_init=2e-3,max_iter=1,random_state=1,warm_start=True);ix=np.flatnonzero(z)
        rng=np.random.default_rng(1)
        for i in range(ep):
            m.learning_rate_init=2e-3*(1 if i<ep*.5 else .3 if i<ep*.8 else .08)
            if hasattr(m,'_optimizer'):m._optimizer.learning_rate_init=m.learning_rate_init
            j=rng.permutation(ix)
            for a in range(0,len(j),512):m.partial_fit(N[j[a:a+512]],Y[j[a:a+512]])
            if i%10==9:p=sg(2*m.predict(N));cmp(f'net {hid} ep {i+1} {time.time()-t0:.0f}s',p)
        np.save(f'n{name}.npy',p);pickle.dump(m,open(f'n{name}.pkl','wb'))
