// Game model. Trained on 2018-24 NFL play-by-play, tested on 2025-26. See analysis/game_model/.
const GMD=__MODEL__;
const GM=(()=>{const D=GMD,B=D.AB.length,ix=Object.fromEntries([...D.AB].map((c,i)=>[c,i])),NT=D.ti.length,DP=[];for(let t=0;t<NT;t++){const r=[];for(let m=0;m<49;m++){const k=(t*49+m)*2;r.push((ix[D.W[k]]*B+ix[D.W[k+1]])/(B*B-1))}DP.push(r)}
const cl=(v,a,b)=>Math.max(a,Math.min(b,v)),lin=(c,x)=>c[0]+x.reduce((s,v,i)=>s+v*c[i+1],0),sig=z=>1/(1+Math.exp(-z)),lg=p=>{p=cl(p,.004,.996);return Math.log(p/(1-p))},V=[7,3,2,-7,-3,-2,0];
const net=(L,x)=>{L.forEach(([w,b],k)=>{x=w.map((r,j)=>{let s=b[j];for(let i=0;i<r.length;i++)s+=r[i]*x[i];return k<L.length-1?Math.tanh(s):s})});const m=Math.max(...x),e=x.map(v=>Math.exp(v-m)),t=e.reduce((a,b)=>a+b);return e.map(v=>v/t)};
const half=T=>T>1800?T-1800:T;
const ep=q=>{const {yl,dn,to,do:o}=q,ds=Math.min(q.ds,yl),hs=half(q.T),x=[yl/50-1,Math.log(yl)/2-1.5,...[1,2,3,4].map(i=>+(dn===i)),Math.log(ds)/1.5-1,ds/10-.8,+(ds>=yl),hs/900-1,Math.exp(-hs/120),Math.exp(-hs/30),to/3,o/3,Math.exp(-hs/120)*(yl/50-1)];let s=0;D.ep.forEach(L=>net(L,x).forEach((p,i)=>s+=p*V[i]/D.ep.length));return s};
const dpv=(s,T)=>{s=cl(s,-24,24)+24;const t=cl(T,0,1800)/5;let i=0;while(i<NT-2&&D.ti[i+1]<=t)i++;const v=cl((t-D.ti[i])/(D.ti[i+1]-D.ti[i]),0,1),a=Math.floor(s),b=Math.min(a+1,48),u=s-a,f=r=>(1-u)*r[a]+u*r[b];return (1-v)*f(DP[i])+v*f(DP[i+1])};
const core=(q,e)=>{const {s,T,yl,dn,spr,to,do:o,ko}=q,ds=Math.min(q.ds,yl),hs=half(T),t=T/3600,r=Math.sqrt(t),k=Math.sqrt(t+.004),E=Math.exp(-T/200),g=x=>Math.tanh(x/2)*2,h=Math.tanh,n=5-dn,burn=6*n+37*Math.max(0,n-1-o),kz=h((T-burn)/45),e2=Math.exp(-T/60),a=lg(dpv(s,T)),b=lg(dpv(s+e-1.3,T)),e3=Math.exp(-T/300),S=Math.sign(s),fr=sig((38-yl)/5),z0=+(s===0),t3=+(s===-3),u2=+(s===-1||s===-2),L8=+(s>3&&s<=8);
return sig(lin(D.wp,[a,b,a*e3,b*e3,s/10,g(s/13/k),g((s+e)/13/k),g((s+e+spr*t)/13/k),e/3-.5,t*2-1,r*2-1,Math.exp(-hs/120),E,E*h(s/2),E*h((s+3)/2),E*h((s-3)/2),E*h((s+7.5)/2),E*h((s-7.5)/2),yl/50-1,...[1,2,3,4].map(i=>+(dn===i)),Math.log(ds)/1.5-1,spr/7,spr*r/7,to/3,o/3,E*to/3*S,E*o/3*S,E*(yl/50-1),ko,ko*r,E*(s>0)*kz,e2*(s>0),e2*h(s/2),e2*(s<-3),e2*(s<0)*(yl/50-1),e2*(s===0)*(yl/50-1),E*o/3*(s>0)*kz,E*z0,e2*z0,E*t3,e2*t3,e2*z0*fr,e2*t3*fr,e2*u2*fr,E*u2,E*L8*fr,E*(s>0&&s<=3)*fr,E*L8,Math.exp(-T/600)*(s>3&&s<=6)*fr]))};
const fgp=d=>sig(lin(D.fg,[d/10,Math.max(0,d-45)/10,Math.max(0,d-55)/10]));
// one play left: field goal or a shot at the end zone
const lastPlay=(s,yl)=>{const f=yl<=48?fgp(yl+18):0,h=yl<=1?.5:yl<=5?.5-(yl-1)*.0375:yl<=10?.35-(yl-5)*.02:yl<=20?.25-(yl-10)*.013:yl<=40?.12-(yl-20)*.0035:Math.max(.005,.05-(yl-40)*.001);return s>0?.995:s===0?.5+.5*Math.max(f,h):s>-3?Math.max(f,h):s===-3?Math.max(f*.5,h):s>-7?h:s===-7?h*.5:s===-8?h*.24:0};
const wp=q=>{if(q.T<=0)return q.s>0?1:q.s<0?0:.5;let p=core(q,ep(q));if(q.T<=1800){const n=5-q.dn,burn=6*(n-1)+37*Math.max(0,n-1-q.do);if(q.s>0&&q.T<=burn)return .998;if(q.s>0){const m=4-q.dn;p=Math.max(p,1-dpv(-q.s,Math.max(0,q.T-6*m-37*Math.max(0,m-q.do)-8)))}const w=cl((30-q.T)/22,0,1);if(w)p=(1-w)*p+w*lastPlay(q.s,q.yl)}return cl(p,q.s<-16&&q.T<60?0:.001,.999)};
const tick=(T,dt)=>T>1800?Math.max(1801,T-dt):Math.max(0,T-dt);
// win probability for the team on offense if the other team takes over with m = our lead
const give=(q,m,yl,dt)=>1-wp({s:-m,T:tick(q.T,dt),yl:cl(Math.round(yl),1,99),dn:1,ds:Math.min(10,cl(yl,1,99)),spr:-q.spr,to:q.do,do:q.to,ko:q.T>1800?1-q.ko:0});
const KO=69,XP=.955,TP=.48;
const kick=(q,m)=>give(q,m,KO,5),tryv=(q,m)=>{let a=kick(q,m),b=kick(q,m+1),c=kick(q,m+2);if(q.T<=1800){const f=k=>1-dpv(-(m+k),q.T),h=v=>XP*v[1]+(1-XP)*v[0],v=[f(0),f(1),f(2)],d=h([a,b])-h(v);[a,b,c]=v.map(x=>cl(x+d,0,1))}return {kick:XP*b+(1-XP)*a,two:TP*c+(1-TP)*a,need:(XP*b+(1-XP)*a-a)/(c-a)}};
const conv=(ds,yl)=>{ds=Math.min(ds,yl);const g=+(ds>=yl),l=Math.log(ds);return sig(lin(D.cv,[l,ds/10,+(ds===1),(yl<=20?20-yl:0)/20,g,g*l,1,l]))};
const mean=a=>a.reduce((x,y)=>x+y,0)/a.length;
const fourth=q=>{const ds=Math.min(q.ds,q.yl),p=conv(ds,q.yl),X=D.ex[ds<=1?0:ds<=3?1:ds<=6?2:ds<=10?3:4],dt=Math.min(20,q.T/2),good=mean(X.map(x=>{const y=ds+x;if(y>=q.yl){const v=tryv({...q,T:tick(q.T,5)},q.s+6);return Math.max(v.kick,v.two)}const n=q.yl-y;return wp({...q,T:tick(q.T,dt),yl:n,dn:1,ds:Math.min(10,n)})})),bad=give(q,q.s,100-q.yl,6),o=[{k:'Go for it',v:p*good+(1-p)*bad,p,good,bad}];
if(q.yl<=48){const f=fgp(q.yl+18),g=kick(q,q.s+3),b=give(q,q.s,Math.min(80,93-q.yl),5);o.push({k:'Field goal',v:f*g+(1-f)*b,p:f,good:g,bad:b})}
if(q.yl>=33){const P=D.pu[cl(Math.round((q.yl-35)/5),0,12)];o.push({k:'Punt',v:mean(P.map(y=>give(q,q.s,y,8)))})}
const g=o[0],alt=Math.max(...o.slice(1).map(x=>x.v));return {o:o.slice().sort((a,b)=>b.v-a.v),need:(alt-bad)/(good-bad),p}};
return {ep,wp,fourth,tryv,fgp,conv,core,kick,KO}})();
