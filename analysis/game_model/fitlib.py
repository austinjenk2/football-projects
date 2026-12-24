import numpy as np
def newton(X,y,k,lam,wt=None,it=12):
    """ridge logistic by Newton steps, in chunks; lam is per-row strength on standardized columns"""
    ix=np.flatnonzero(k);mu=np.zeros(X.shape[1]);sq=mu.copy()
    for a in range(0,len(ix),100000):Z=X[ix[a:a+100000]].astype(np.float64);mu+=Z.sum(0);sq+=(Z**2).sum(0)
    n=len(ix);mu/=n;sd=np.sqrt(np.maximum(sq/n-mu**2,0))+1e-6;b=np.zeros(X.shape[1]+1);P=np.eye(len(b))*lam*n;P[0,0]=0
    for _ in range(it):
        H=P.copy();g=-P@b
        for a in range(0,len(ix),100000):
            j=ix[a:a+100000];Z=np.column_stack([np.ones(len(j)),(X[j]-mu)/sd]);p=1/(1+np.exp(-Z@b));w=p*(1-p);H+=(Z*w[:,None]).T@Z;g+=Z.T@(y[j]-p)
        dlt=np.linalg.solve(H,g);b+=dlt
        if np.abs(dlt).max()<1e-4:break
    c=b[1:]/sd;return c,b[0]-(c*mu).sum()
def pred(X,m):
    out=np.empty(len(X))
    for a in range(0,len(X),100000):out[a:a+100000]=X[a:a+100000]@m[0]+m[1]
    return 1/(1+np.exp(-out))
