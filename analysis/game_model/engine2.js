// Game model, version 2. Learned from 2006-26 NFL play-by-play and the public nflverse model's probabilities. See analysis/game_model/.
const GMD=__MODEL__;
const GM=(()=>{const D=GMD,B=D.AB.length,ix=Object.fromEntries([...D.AB].map((c,i)=>[c,i])),NT=D.ti.length,DP=[];for(let t=0;t<NT;t++){const r=[];for(let m=0;m<49;m++){const k=(t*49+m)*2;r.push((ix[D.W[k]]*B+ix[D.W[k+1]])/(B*B-1))}DP.push(r)}
const cl=(v,a,b)=>Math.max(a,Math.min(b,v)),lin=(c,x)=>c[0]+x.reduce((s,v,i)=>s+v*c[i+1],0),sig=z=>1/(1+Math.exp(-z)),lg=p=>{p=cl(p,.004,.996);return Math.log(p/(1-p))},V=[7,3,2,-7,-3,-2,0],h=Math.tanh;
const raw=(L,x)=>{for(let k=0;k<L.length;k++){const [w,b]=L[k],o=new Array(w.length);for(let j=0;j<w.length;j++){const r=w[j];let s=b[j];for(let i=0;i<r.length;i++)s+=r[i]*x[i];o[j]=k<L.length-1?Math.tanh(s):s}x=o}return x};
const soft=x=>{const m=Math.max(...x),e=x.map(v=>Math.exp(v-m)),t=e.reduce((a,b)=>a+b);return e.map(v=>v/t)};
const half=T=>T>1800?T-1800:T;
const exb=(yl,dn,ds)=>[yl/50-1,Math.log(yl)/2-1.5,+(dn===1),+(dn===2),+(dn===3),+(dn===4),Math.log(ds)/1.5-1,ds/10-.8,+(ds>=yl)];
const ep=q=>{const {yl,dn,to=3,do:o=3}=q,ds=Math.min(q.ds,yl),hs=q.ot?Math.max(1,q.T):half(q.T),x=[...exb(yl,dn,ds),hs/900-1,Math.exp(-hs/120),Math.exp(-hs/30),to/3,o/3,Math.exp(-hs/120)*(yl/50-1)];let s=0;D.ep.forEach(L=>soft(raw(L,x)).forEach((p,i)=>s+=p*V[i]/D.ep.length));return s};
const dpv=(s,T)=>{s=cl(s,-24,24)+24;const t=cl(T,0,1800)/5;let i=0;while(i<NT-2&&D.ti[i+1]<=t)i++;const v=cl((t-D.ti[i])/(D.ti[i+1]-D.ti[i]),0,1),a=Math.floor(s),b=Math.min(a+1,48),u=s-a,f=r=>(1-u)*r[a]+u*r[b];return (1-v)*f(DP[i])+v*f(DP[i+1])};
const core=(q,e)=>{const {s,T,yl,dn,spr=0,to,do:o,ko=0,hm=0,qo=0,qd=0}=q,tot=((q.tot??44)-44)/10,ds=Math.min(q.ds,yl),hs=half(T),t=T/3600,r=Math.sqrt(t),k=Math.sqrt(t+.004),b1=(s+e*.9+spr*t)/13/k,E1=Math.exp(-T/200),E2=Math.exp(-T/60),n=5-dn,burn=6*n+37*Math.max(0,n-1-o),st=a=>E1*h((s+a)*1.5);
return sig(2*raw(D.wp,[s/10,h(b1/2)*2,h(s/13/k/2)*2,lg(dpv(s,T))/2,lg(dpv(s+e-1.3,T))/2,spr/7,spr*r/7,e/3-.5,t*2-1,r*2-1,Math.exp(-hs/120),Math.exp(-hs/30),E1,E2,yl/50-1,Math.log(yl)/2-1.5,+(dn===1),+(dn===2),+(dn===3),+(dn===4),Math.log(ds)/1.5-1,to/3*2-1,o/3*2-1,ko*2-.5,hm*2,h((T-burn)/45)*(s>0)*E1*3,E1*h(s/2),st(3.5),st(-3.5),st(8.5),st(-8.5),E1*(s===0)*2,sig((38-yl)/5)*E1*3,tot,tot*r,qo,qd,qo*r,qd*r])[0])};
const fgp=d=>sig(lin(D.fg,[d/10,Math.max(0,d-45)/10,Math.max(0,d-55)/10]));
const lastPlay=(s,yl)=>{const f=yl<=48?fgp(yl+18):0,x=yl<=1?.5:yl<=5?.5-(yl-1)*.0375:yl<=10?.35-(yl-5)*.02:yl<=20?.25-(yl-10)*.013:yl<=40?.12-(yl-20)*.0035:Math.max(.005,.05-(yl-40)*.001);return s>0?.995:s===0?.5+.5*Math.max(f,x):s>-3?Math.max(f,x):s===-3?Math.max(f*.5,x):s>-7?x:s===-7?x*.5:s===-8?x*.24:0};
// overtime, played out drive by drive. both = each team is guaranteed the ball
const OTs={},QS=[.35,.7,1.05,1.6];
const oP=(yl,dn,ds,need)=>{ds=Math.min(ds,yl);const fr=sig((36-yl)/4),a=+(need===1),b=+(need===2),z=yl/50-1,x=[...exb(yl,dn,ds),fr,fr*(dn===4),a,b,a*z,b*z,b*fr,a*fr,b*(dn===4)];return soft(D.ot[0].map((r,k)=>r.reduce((s,v,i)=>s+v*x[i],D.ot[1][k])))};
const oD=(yl,dn,sc)=>{const a=D.ot[2][sc?0:1];return Math.max(8,a[0]+a[1]*(yl/50-1)+a[2]*(dn===3)+a[3]*(dn===4))};
const OT=(both,L)=>{const key=both+'|'+L;if(OTs[key])return OTs[key];const N=L/10,o={both,L,sd:Array(N+1).fill(.5),t3:Array(N+1).fill(0),t7:Array(N+1).fill(0),f:Array(N+1).fill(.5)},ip=(a,u)=>{const i=Math.min(Math.floor(u),N),j=Math.min(i+1,N);return a[i]*(1-(u-Math.floor(u)))+a[j]*(u-Math.floor(u))};
const mix=(t,d,fn,late)=>QS.reduce((r,k)=>{const u=t-d*k/10;return r+(u<=0?late:fn(u))},0)/4;
o.sdv=(p,a,b,t)=>(p[0]+p[1])*mix(t,a,()=>1,.62)+p[2]*mix(t,b,u=>1-ip(o.sd,u),.5);
o.trail=(p,m,a,b,t)=>m===3?p[0]*mix(t,a,()=>1,.35)+p[1]*mix(t,a,u=>1-ip(o.sd,u),.3):p[0]*mix(t,a,u=>Math.max(.48,.945*(1-ip(o.sd,u))),.3);
o.first=(p,a,b,t)=>p[0]*mix(t,a,both?u=>1-ip(o.t7,u):()=>1,.8)+p[1]*mix(t,a,u=>1-ip(o.t3,u),.6)+p[2]*mix(t,b,u=>1-ip(o.sd,u),.5);
const p0=oP(69,1,10,0),p3=oP(69,1,10,1),p7=oP(69,1,10,2),A=oD(69,1,1),Bn=oD(69,1,0);for(let t=1;t<=N;t++){o.sd[t]=o.sdv(p0,A,Bn,t);o.t3[t]=o.trail(p3,3,A,Bn,t);o.t7[t]=o.trail(p7,7,A,Bn,t);o.f[t]=o.first(p0,A,Bn,t)}return OTs[key]=o};
const wpOT=q=>{const o=OT(q.both!==false,q.L||600),st=q.st||1,m=q.s;if(q.T<=0)return m>0?1:m<0?0:.5;if(m>0)return .99;const t=q.T/10,a=oD(q.yl,q.dn,1),b=oD(q.yl,q.dn,0);let v=st===1&&m===0?o.first(oP(q.yl,q.dn,q.ds,0),a,b,t):m===0?o.sdv(oP(q.yl,q.dn,q.ds,0),a,b,t):m<-8?.003:o.trail(oP(q.yl,q.dn,q.ds,m>=-3?1:2),m>=-3?3:7,a,b,t);v=cl(v,.003,.997);return sig(Math.log(v/(1-v))+.045*(q.spr||0)*Math.sqrt(q.T/(q.L||600)))};
const wp=q=>{if(q.ot)return wpOT(q);if(q.T<=0)return q.s>0?1:q.s<0?0:.5;let p=core(q,ep(q));if(q.T<=1800){const n=5-q.dn,burn=6*(n-1)+37*Math.max(0,n-1-q.do);if(q.s>0&&q.T<=burn)return .998;const w=cl((14-q.T)/9,0,1);if(w)p=(1-w)*p+w*lastPlay(q.s,q.yl)}return cl(p,q.s<-16&&q.T<60?0:.001,.999)};
const tick=(T,dt)=>T>1800?Math.max(1801,T-dt):Math.max(0,T-dt);
const give=(q,m,yl,dt)=>{yl=cl(Math.round(yl),1,99);const x={...q,s:-m,yl,dn:1,ds:Math.min(10,yl),spr:-(q.spr||0),to:q.do,do:q.to,hm:-(q.hm||0),qo:q.qd,qd:q.qo};if(q.ot){const st=q.st||1;if(st>=2&&m!==0||st===1&&m>=6&&q.both===false||st>=3&&m>0)return m>0?1:0;return 1-wp({...x,T:Math.max(1,q.T-dt),st:st===1&&m!==0?2:3})}return 1-wp({...x,T:tick(q.T,dt),ko:q.T>1800?1-(q.ko||0):0})};
const KO=69,XP=.955,TP=.48;
const kick=(q,m)=>give(q,m,KO,5),tryv=(q,m)=>{if(q.ot&&(q.st||1)>=2&&m>0)return {kick:1,two:1,need:0};let a=kick(q,m),b=kick(q,m+1),c=kick(q,m+2);if(!q.ot&&q.T<=1800){const f=k=>1-dpv(-(m+k),q.T),H=v=>XP*v[1]+(1-XP)*v[0],v=[f(0),f(1),f(2)],d=H([a,b])-H(v);[a,b,c]=v.map(x=>cl(x+d,0,1))}return {kick:XP*b+(1-XP)*a,two:TP*c+(1-TP)*a,need:(XP*b+(1-XP)*a-a)/(c-a)}};
const conv=(ds,yl)=>{ds=Math.min(ds,yl);const g=+(ds>=yl),l=Math.log(ds);return sig(lin(D.cv,[l,ds/10,+(ds===1),(yl<=20?20-yl:0)/20,g,g*l,1,l]))};
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const fourth=q=>{const ds=Math.min(q.ds,q.yl),p=conv(ds,q.yl),X=D.ex[ds<=1?0:ds<=3?1:ds<=6?2:ds<=10?3:4],dt=Math.min(20,q.T/2),tk=q.ot?(T,d)=>Math.max(1,T-d):tick,good=mean(X.map(x=>{const y=ds+x;if(y>=q.yl){const v=tryv({...q,T:tk(q.T,5)},q.s+6);return Math.max(v.kick,v.two)}const n=q.yl-y;return wp({...q,T:tk(q.T,dt),yl:n,dn:1,ds:Math.min(10,n)})})),bad=give(q,q.s,100-q.yl,6),o=[{k:'Go for it',v:p*good+(1-p)*bad,p,good,bad}];
if(q.yl<=48){const f=fgp(q.yl+18),g=kick(q,q.s+3),b=give(q,q.s,Math.min(80,93-q.yl),5);o.push({k:'Field goal',v:f*g+(1-f)*b,p:f,good:g,bad:b})}
if(q.yl>=33){const P=D.pu[cl(Math.round((q.yl-35)/5),0,12)];o.push({k:'Punt',v:mean(P.map(y=>give(q,q.s,y,8)))})}
const alt=Math.max(...o.slice(1).map(x=>x.v));return {o:o.slice().sort((a,b)=>b.v-a.v),need:(alt-bad)/(good-bad),p}};
return {ep,wp,fourth,tryv,fgp,conv,core,kick,KO,wpOT}})();
