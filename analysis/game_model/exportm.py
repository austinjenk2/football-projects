import pickle,json,numpy as np
m=pickle.load(open('net_ship.pkl','rb'));E1,E2=pickle.load(open('ep.pkl','rb'));old=json.load(open('model.json'));C,I,D=pickle.load(open('ot.pkl','rb'))
f=lambda a:[[float(f'{v:.4g}') for v in r] for r in np.asarray(a).T.tolist()];g=lambda b:[float(f'{v:.4g}') for v in b]
net=lambda M:[[f(w),g(b)] for w,b in zip(M.coefs_,M.intercepts_)]
json.dump({'ep':[net(x) for x in E2],'wp':net(m),'ti':old['ti'],'W':old['W'],'AB':old['AB'],'fg':old['fg'],'pu':old['pu'],'cv':old['cv'],'ex':old['ex'],'ot':[[g(r) for r in C],g(I),[g(x) for x in D]]},open('model.json','w'),separators=(',',':'))
import os;print(os.path.getsize('model.json'))
import stf as Z
w=np.load('NX.npy');p=1/(1+np.exp(-2*m.predict(w)));q=Z.q;r=np.random.default_rng(3).choice(np.flatnonzero(Z.S>=2023),3000,False)
json.dump([dict(s=float(Z.s[i]),T=float(Z.T[i]),yl=float(Z.yl[i]),dn=int(Z.dn[i]),ds=float(Z.ds[i]),spr=float(Z.spr[i]),to=float(Z.to[i]*3),do=float(Z.do[i]*3),ko=float(Z.ko[i]),tot=float(Z.tot[i]*10+44),hm=float(Z.hm[i]),qo=float(Z.qo[i]),qd=float(Z.qd[i]),e=float(Z.e[i]),w=float(p[i])) for i in r],open('chk.json','w'))
import ot;M=ot.OT(True,600);rs=[]
for st,mm in((1,0),(2,-7),(2,-3),(2,0),(3,0)):
    for T in(560,300,60):
        for yl,dn,ds in((69,1,10),(30,3,4),(45,4,2)):rs.append([st,mm,T,yl,dn,ds,3.,M.wp(st,mm,T,yl,dn,ds,3.)])
json.dump(rs,open('chkot.json','w'))
