// Game simulator: plays a game snap by snap with real NFL play outcomes (2023-26), team strength and each player's share of the ball
const mkSim=(E,GMx,PU,CAL)=>{
const R=Math.random,pick=a=>a[Math.floor(R()*a.length)],lgt=p=>Math.log(p/(1-p)),sg=z=>1/(1+Math.exp(-z)),cl=(v,a,b)=>Math.max(a,Math.min(b,v));
const gs=()=>Math.sqrt(-2*Math.log(1-R()))*Math.cos(2*Math.PI*R());
const smp=q=>{return q[Math.floor(R()*q.length)]};
const choose=(L,k)=>{let t=0;for(const p of L)t+=p[k];let r=R()*t;for(const p of L){r-=p[k];if(r<=0)return p}return L[L.length-1]};
// strength a: points a game better or worse than average for this offense against this defense
const env=(T,a)=>({a,T,cp:a*CAL.cp,yd:1+a*CAL.yd,rn:1+a*CAL.rn,bad:-a*CAL.bad,pl:T.pl||0});
const play=(o)=>{ // one full game. o: {H,A (teams), aH,aA (strength), ot:{both,len}, po}
const S=[0,0],to=[3,3],log=o.log?[]:null,st=o.stats,n=o.noise??CAL.noise,EV=[env(o.H,o.aH+gs()*n),env(o.A,o.aA+gs()*n)];
let q=1,ck=900,poss=R()<.5?0:1,first=poss,yl=69,dn=1,ds=10,over=false,otd=0,sd=false;
const T=()=>q>4?ck:(4-q)*900+ck,hs=()=>q<=2?(2-q)*900+ck:q<=4?(4-q)*900+ck:ck;
const rec=(t,r,y,qb,w)=>{if(log)log.push([poss,q,Math.round(ck),dn,ds,yl,t+r,y,qb,w,3,S[0],S[1],to[0],to[1],0,0])};
const turn=(y,k)=>{poss=1-poss;yl=cl(Math.round(y),1,99);dn=1;ds=Math.min(10,yl);if(q>4){otd++;if(otd>=2)sd=true;if(S[0]!==S[1]&&otd>=2)over=true}};
const run=s=>{ck-=s;if(ck<=0){if(q===1||q===3){q++;ck+=900;if(ck>900)ck=900}else if(q===2){q=3;ck=900;poss=1-first;yl=KO();dn=1;ds=10;to[0]=to[1]=3;return true}else if(q===4){if(S[0]!==S[1]){over=true;return true}q=5;ck=o.otl||600;poss=R()<.5?0:1;yl=KO();dn=1;ds=10;otd=0;sd=false;to[0]=to[1]=o.po?3:2;return true}else{if(S[0]===S[1]&&o.po){ck=900;q++;return false}over=true;return true}}return false};
const KO=()=>cl(Math.round(69+gs()*6),35,95);
const score=(k,p)=>{S[k]+=p};
const td=(k,w,how)=>{score(k,6);const m=S[k]-S[1-k];let r;if(q>4&&(sd||!o.both)){over=true;return}const two=T()<900&&q<=4&&[-10,-8,-5,-4,-2,1,5].includes(m)||q>4&&otd===1&&m===-1;if(two){r=R()<.48?'T1':'T0';if(r==='T1')score(k,2)}else{r=R()<.955?'K1':'K0';if(r==='K1')score(k,1)}if(log)log.push([k,q,Math.round(ck),1,2,2,'T'+r,0,-1,-1,3,S[0]-(k===0?r==='T1'?2:r==='K1'?1:0:0),S[1]-(k===1?r==='T1'?2:r==='K1'?1:0:0),to[0],to[1],0,0])};
yl=KO();let g=0;
while(!over&&g++<260){
const k=poss,X=EV[k],Tm=X.T,s=S[k]-S[1-k],t=T(),h=hs(),z=yl<=10?0:yl<=20?1:2,d3=Math.min(3,dn)-1;
// kneel out a lead
if(q===4&&s>0&&t<=(4-dn)*40+4-Math.min(to[1-k],4-dn)*36){over=true;break}
const hurry=(q===2&&ck<120&&s<9)||(q===4&&s<0&&t<(s<-8?420:240))||(q>4&&ck<120);
const pe=R();if(pe<CAL.pen){const def=pe<CAL.pen*.52,py=def?Math.min(yl-1,R()<.4?5:R()<.75?10:15+Math.round(R()*12)):-(R()<.55?5:10);if(yl-py<96){const fd=def&&(R()<.62||py>=ds);rec('E',fd?'B':'A',py,-1,-1);yl-=py;if(fd){dn=1;ds=Math.min(10,yl)}else ds-=py;if(ds<=0){dn=1;ds=Math.min(10,yl)}continue}}
if(dn===4){const fgd=yl+18,fp=GMx.fgp(fgd),must=q===4&&s<0&&(t<120&&s<-3||t<40&&s<-3||t<300&&s<-8&&yl>50)||q>4&&otd===1&&s<0&&(s<-3||fgd>58);let go;
if(must)go=true;else if(q===4&&t<240&&s<0&&s>=-3&&fgd<=57)go=ds<=1&&R()<.3;else if(q===4&&t<200&&s<0&&yl>39)go=true;else{const zi=yl<=5?0:yl<=38?1:yl<=50?2:yl<=65?3:4;go=R()<E.go[zi][ds<=1?0:ds<=3?1:ds<=6?2:3]}
if(ck<8&&(q===2||q===4)&&fgd<=62&&(q===2||s>=-3))go=false;
if(!go){if(fgd<=59||fgd<=63&&ck<10){const gd=R()<fp;rec('F',gd?'G':'M',fgd,-1,Tm.k??-1);run(5);if(gd){score(k,3);if(q>4&&(sd||S[k]>S[1-k]&&otd>=1)){over=true;break}if(!over)turn(KO())}else if(!over)turn(100-Math.min(80,yl+7));continue}
rec('U','',0,-1,-1);const Y=pick(PU[cl(Math.round((yl-35)/5),0,12)]);if(run(9)){if(over)break;continue}turn(Y);continue}}
else if((q===2||q===4&&s<=0&&s>=-3||q>4&&sd)&&ck<(q>4?0:7)&&yl<=42){const fgd=yl+18,gd=R()<GMx.fgp(fgd);rec('F',gd?'G':'M',fgd,-1,Tm.k??-1);if(gd)score(k,3);ck=0;run(1);continue}
else if(q>4&&sd&&yl<=22&&s===0&&R()<.5){const gd=R()<GMx.fgp(yl+18);rec('F',gd?'G':'M',yl+18,-1,Tm.k??-1);if(gd){score(k,3);over=true;break}run(5);turn(100-Math.min(80,yl+7));continue}
const L=E.pc,f=[+(dn===1),+(dn===2),+(dn>=3),dn===2?Math.log(ds):0,dn>=3?Math.log(ds):0,+(yl<=5),Math.tanh(s/8)*Math.exp(-t/900),Math.tanh(s/14)*Math.exp(-t/1800),+(h<120&&s<=3),+(s<0)*Math.exp(-t/300)];
const pp=sg(f.reduce((a,v,i)=>a+v*L[i],0)+X.pl),pass=R()<pp;let y=0,stop=false,res='',ty='R',w=-1,qb=Tm.qb.i,lost=false,int=false;
if(pass){ty='P';const Q=Tm.qb;if(R()<sg(lgt(E.sack[d3])+X.bad+Q.sk)){res='S';y=Math.min(0,Math.round(smp(E.sy)));w=qb;if(st)st(k,Q,'sk',1)}
else if(R()<sg(lgt(E.scr[d3])+Q.sc)){res='X';y=Math.round(smp(E.scy));w=qb;if(st)st(k,Q,'ca',1)}
else{const tg=choose(Tm.pl_t,'t');w=tg.i;if(st){st(k,Q,'at',1);st(k,tg,'tg',1)}
if(R()<sg(lgt(E.int)+X.bad*1.2+Q.it)){res='I';int=true;stop=true}
else if(R()<sg(lgt(E.cp[z][(ds>6?3:0)+d3])+X.cp+tg.c+Q.cp)){res='C';y=Math.round(smp(E.comp[z])*X.yd*tg.y*Q.y);if(st){st(k,Q,'cm',1);st(k,tg,'rc',1)}}
else{res='N';stop=true}}}
else{const rb=choose(Tm.pl_r,'r');w=rb.i;y=Math.round(smp(E.run[yl<=5?0:ds<=2?1:2])*X.rn*rb.rn+(R()<.5?0:0));if(st)st(k,rb,'ca',1)}
if(!int&&R()<E.fum*Math.exp(X.bad*.6)&&res!=='N')lost=true;
y=cl(y,yl-99,yl);const isTD=!int&&!lost&&y>=yl&&res!=='N';
rec(ty,res,int?0:y,pass?qb:-1,w);if(log&&isTD)log[log.length-1][15]=8;if(log&&lost)log[log.length-1][15]=4;
if(st){if(res==='C'){st(k,Tm.qb,'py',y);const p=Tm.all[w];st(k,p,'ry',y);if(isTD){st(k,Tm.qb,'pt',1);st(k,p,'rt',1)}}else if(res==='I')st(k,Tm.qb,'in',1);else if(ty==='R'||res==='X'){const p=Tm.all[w];st(k,p,'cy',y);if(isTD)st(k,p,'ct',1)}}
let sec=stop||isTD?6:hurry?(R()<.45?7:19):(q===4&&s>0&&t<360?41:CAL.sec);if(!stop&&!isTD&&t<150&&q===4&&s>0&&to[1-k]>0){to[1-k]--;sec=6}else if(!stop&&!isTD&&hurry&&to[k]>0&&R()<.3&&h<100){to[k]--;sec=6}
const newHalf=run(sec+(gs()*4>4?3:0));
if(isTD){const was=k;if(newHalf&&!over){td(was);continue}if(over){S[was]+=6;over=S[0]!==S[1]||q>4;if(!over){q=4;ck=0;}break}td(was);if(over)break;if(q>4&&!o.both){over=true;break}turn(KO());continue}
if(over)break;if(newHalf)continue;
if(int||lost){if(R()<(int?.085:.05)){const nk=1-k;S[nk]+=6;if(q>4){over=true;break}if(R()<.95)S[nk]+=1;if(log)log[log.length-1][15]|=16;yl=KO();dn=1;ds=10;continue}turn(int?cl(100-(yl-Math.round(10+gs()*9)),5,95):100-cl(yl-y,1,99));continue}
yl-=y;if(yl>=100){S[1-k]+=2;if(log)log[log.length-1][15]|=32;if(q>4){over=true;break}turn(62);continue}
if(y>=ds){dn=1;ds=Math.min(10,yl)}else if(dn===4)turn(100-yl);else{dn++;ds-=y}
}
return {S,log,q}};
return {play}};
if(typeof module!=='undefined')module.exports=mkSim;
