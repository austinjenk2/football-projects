import numpy as np,pickle,time,sys
from sklearn.neural_network import MLPRegressor
NX=np.load('NX.npy');p=np.load('teach.npy');S=np.load('S.npy');lg=lambda p:np.log(np.clip(p,2e-3,1-2e-3)/(1-np.clip(p,2e-3,1-2e-3)));Y=np.clip(lg(p),-6,6)/2;ix=np.flatnonzero(S<=2024);rng=np.random.default_rng(1);t0=time.time()
m=MLPRegressor(hidden_layer_sizes=(96,64),activation='tanh',alpha=1e-7,learning_rate_init=2e-3,random_state=1);E=int(sys.argv[1])
for i in range(E):
    if hasattr(m,'_optimizer'):m._optimizer.learning_rate_init=2e-3*.5*(1+np.cos(np.pi*i/E))+2e-5
    j=rng.permutation(ix)
    for a in range(0,len(j),1024):m.partial_fit(NX[j[a:a+1024]],Y[j[a:a+1024]])
    if i%10==9:print(i+1,round(time.time()-t0),'miss from teacher, pts',round(100*np.abs(1/(1+np.exp(-2*m.predict(NX[::9])))-p[::9]).mean(),3),flush=True);pickle.dump(m,open('net_ship.pkl','wb'))
