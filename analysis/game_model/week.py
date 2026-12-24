"""This week's games: model line, why, and every player's role with current injuries."""
import pandas as pd,numpy as np,json,sys,warnings;warnings.filterwarnings('ignore')
import inj as I, tm, proj as J
from sklearn.linear_model import Ridge
SEA=2026;o=I.o;GR=I.GR
tm.run.TQ={};R,ST=tm.run(.075,1/400,.6);f=tm.feats(R)
ros=pd.read_csv(f'd/ros_{SEA}.csv',low_memory=False);inj=pd.read_csv(f'd/inj_{SEA}.csv');sn=I.sn[I.sn.season==SEA];dc=pd.read_csv(f'd/dc_{SEA}.csv',low_memory=False);dc=dc[dc.dt==dc.groupby('team').dt.transform('max')]
WK=int(sys.argv[1]) if len(sys.argv)>1 else int(o[(o.season==SEA)&o.result.isna()].week.min());weeks=[w for w in(WK,WK+1) if o[(o.season==SEA)&(o.week==w)].spread_line.notna().any()]
last=ros[ros.week==ros.groupby('team').week.transform('max')].drop_duplicates('gsis_id');IW=inj.week.max();ij=inj[inj.week==IW].set_index('gsis_id').report_status.to_dict();why=inj[inj.week==IW].set_index('gsis_id')[['report_primary_injury','practice_primary_injury','practice_status']].to_dict('index')
reported=set(inj[inj.week==IW].team)
OUTP={}
def status(r):
    s=ij.get(r.gsis_id)
    if r.status in('RES','PUP','NFI','SUS','EXE','NWT'):return 'IR' if r.status=='RES' else 'Out'
    if s in('Out','Doubtful','Questionable'):return s
    if r.status in('CUT','RET','TRD','TRC','TRT','UFA'):return 'gone'
    return 'OK'
last['st']=[status(r) for r in last.itertuples()]
def shares(t):
    x=sn[sn.team==t];wk=sorted(x.week.unique())[-6:];v=x[x.week.isin(wk)&(x.sh>0)];r={}
    for pid,z in v.groupby('pfr_player_id'):
        z=z.sort_values('week');u=z.sh.mean();age=len([w for w in wk if w>z.week.max()]);r[pid]=(u,.75**age if age else 1,z.g.iloc[-1])
    return r
OV={};LST={}
for t in last.team.unique():
    s=shares(t);z=last[last.team==t].drop_duplicates('pfr_id').set_index('pfr_id');c=dict.fromkeys(GR,0.);L=[]
    for pid,(u,fd,g) in s.items():
        if pid not in z.index or not isinstance(pid,str):
            stt='gone';nm=None
        else:stt=z.loc[pid].st;nm=z.loc[pid].full_name
        if stt in('IR','Out','Doubtful','gone') and u>.35 and g in c:c[g]+=u*fd*(.85 if stt=='Doubtful' else 1)
        if nm and u>.35 and stt in('IR','Out','Doubtful','Questionable'):
            k=why.get(z.loc[pid].gsis_id,{});b=k.get('report_primary_injury');b=b if isinstance(b,str) else k.get('practice_primary_injury');L.append([nm,z.loc[pid].position,g,round(u*fd,2),stt,b if isinstance(b,str) else ''])
    OV[t]=c;LST[t]=sorted(L,key=lambda v:-v[3]);SHR={**globals().get('SHR',{}),**{z.loc[i].gsis_id:round(float(v[0]),2) for i,v in s.items() if i in z.index}}
H,A=I.outs('home_team'),I.outs('away_team')
for i,r in enumerate(o.itertuples()):
    if r.season==SEA and r.week in weeks and r.result!=r.result:H[i]=[OV[r.home_team][k] for k in GR];A[i]=[OV[r.away_team][k] for k in GR]
for i,k in enumerate(GR):f['i_'+k]=A[:,i]-H[:,i]
tr=o.result.notna()&(o.season>=2014);M=Ridge(20).fit(f[tr],o.result[tr]);cf=dict(zip(f.columns,M.coef_));print({k:round(v,2) for k,v in cf.items()},round(M.intercept_,2))
q90=lambda i:(lambda a:-.10 if a is None else (a[1]+150*-.10)/(a[0]+150))(ST['Q'].get(i))
VM=J.fitvol(SEA*30+WK);LGP=dict(cp=.645,ypa=7.0,sk=.066,it=.022)
def team(t,opp,k,spr,tot,qbid):
    z=last[(last.team==t)&last.position.isin(['QB','RB','FB','WR','TE'])&(last.st!='gone')&(last.status.isin(['ACT','RES','INA','DEV']))]
    act=list(zip(z.gsis_id,z.full_name,z.position));S0=J.players(t,k,act)
    raw=[];stt=dict(zip(z.gsis_id,z.st));sts=dict(zip(z.gsis_id,z.status));dcr=dc[dc.team==t].drop_duplicates('gsis_id').set_index('gsis_id').pos_rank.to_dict()
    for pid,nm,pos in act:
        u=J.usage(pid,t,k);p={'FB':'RB'}.get(pos,pos)
        if pos=='QB':
            if pid!=qbid and stt[pid]=='OK' and dcr.get(pid,9)>2:continue
            if sts[pid]=='DEV' and pid!=qbid:continue
            u=u or dict(pa=0,pc=0,py=0,pt=0,pi=0,sk=0,ca=0,cy=0,ct=0,cs=0,n=0,gp=0);n=u['pa'];qq=J.PL.get(pid);cs=0
            g=max(1,sum(.5**((k-x)/20) for x in (qq[(qq.k<k)&(qq.k>=k-34)&(qq.attempts>10)].k if qq is not None else [])))
            raw.append([nm,'QB',round((u['ca']+3.2)/(g+1),2),0,round((u['pc']+250*.62)/(n+250),3),round((u['py']+250*6.6)/(n+250),2),round((u['sk']+250*.072)/(n+u['sk']+250),3),round((u['pi']+300*.025)/(n+300),4),round((u['cy']+80*4.4)/(u['ca']+80),2),stt[pid],round(q90(pid),3),1 if pid==qbid else 0,SHR.get(pid,0)]);continue
        if u is None or p not in J.PRI:continue
        a=J.PRI[p];n=u['tg'];sh=u['n']/(u['n']+.25)
        if u['ts']*sh<.015 and u['cs']*sh<.03:continue
        if sts[pid]=='DEV':continue
        if stt[pid]=='IR' and k-u['last']>8:continue
        raw.append([nm,p,round(u['cs']*sh,3),round(u['ts']*sh,3),round((u['rc']+35*a[1])/(n+35),3),round((u['ry']+45*a[0])/(n+45),2),round((u['rt']+60*a[2])/(n+60),3),0,round((u['cy']+80*4.3)/(u['ca']+80),2),stt[pid],0,0,SHR.get(pid,0)])
    v=J.vol(VM,t,opp,k,spr,tot);raw.sort(key=lambda r:(r[1]!='QB',-(r[2]+r[3]) if r[1]!='QB' else -r[11]))
    return {'t':t,'v':[round(float(x),2) for x in(v[0][0],v[0][1],v[1][0],v[1][1])],'p':raw,'inj':LST[t]}
OUTJ=[]
for i,r in o[(o.season==SEA)&o.week.isin(weeks)&o.result.isna()].iterrows():
    k=SEA*30+int(r.week);x=f.loc[i];c={'str':cf['net']*x.net+cf['pts']*x.pts,'qb':cf['q']*x.q+cf['qchg']*x.qchg,'home':M.intercept_+cf['hfa']*x.hfa+cf['hfa21']*x.hfa21+cf['rest']*x.rest,'inj':sum(cf['i_'+g]*x['i_'+g] for g in GR)};own=sum(c.values());sp=r.spread_line;ln=own if pd.isna(sp) else .8*sp+.2*own;tl=44.5 if pd.isna(r.total_line) else r.total_line
    OUTJ.append({'id':r.game_id,'w':int(r.week),'d':r.gameday,'h':team(r.home_team,r.away_team,k,ln,tl,r.home_qb_id),'a':team(r.away_team,r.home_team,k,-ln,tl,r.away_qb_id),'own':round(float(own),1),'sp':None if pd.isna(sp) else float(sp),'tl':float(tl),'c':{a:round(float(b),1) for a,b in c.items()}})
json.dump({'made':str(dc.dt.max())[:10],'g':OUTJ,'iv':{g:round(cf['i_'+g],2) for g in GR},'qv':23.0,'rep':sorted(reported)},open('week.json','w'),separators=(',',':'),ensure_ascii=False)
for x in OUTJ:print(x['id'],'spread',x['sp'],'mine',x['own'],x['c'],[p[0] for p in x['h']['p'] if p[11]],[p[0] for p in x['a']['p'] if p[11]])
import os;print(os.path.getsize('week.json'));print(json.dumps(OUTJ[2]['h'],ensure_ascii=False)[:1800])
