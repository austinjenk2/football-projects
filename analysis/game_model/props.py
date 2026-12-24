"""Do the prop lines beat my projections? Weeks 14 and 15, 2026, lines taken before each kickoff."""
import json,re,numpy as np,pandas as pd,proj as J
from math import exp,log
from scipy.stats import norm,poisson
from scipy.optimize import brentq
s=json.load(open('/tmp/claude-tool-results/f36d6ecb-c76c-5c03-bc97-adf0d5134149/toolu_01TvpBnEnkAdVv1eAz3aN1GT-b9826444.txt'))['result']
i=s.index('[{"season"');rows=json.JSONDecoder().raw_decode(s[i:])[0]
nz=lambda n:re.sub(r'\s+',' ',re.sub(r'\b(jr|sr|ii|iii|iv|v)\b','',re.sub(r"[.'’-]",'',n.lower()))).strip()
B={}
for r in rows:
    gs=r['games'] if isinstance(r['games'],list) else json.loads(r['games'])
    for g in gs:
        if pd.Timestamp(r['fetched_at'])<pd.Timestamp(g['kickoff']):B[(int(r['week']),g['home'],g['away'])]=g
SD=dict(pass_yds=.22,rush_yds=.45,reception_yds=.5);SK=dict(pass_yds=.01,rush_yds=.05,reception_yds=.06)
yd=lambda m,k:max(0,m['line']*(1+SK[k])+max(8,m['line']*SD[k])*norm.ppf(np.clip(m['pOver'],.005,.995)))
pm=lambda m:brentq(lambda l:poisson.sf(int(m['line']),l)-np.clip(m['pOver'],.01,.99),.001,40)
ot={'LAR':'LA','WSH':'WAS'};M=J.fitvol(2026*30+1);R=[]
ps=J.P[J.P.season==2026]
for (w,h,a),g in B.items():
    idx={nz(n):v for n,v in g['players'].items()}
    for t,o in((ot.get(h,h),ot.get(a,a)),(ot.get(a,a),ot.get(h,h))):
        A=ps[(ps.week==w)&(ps.team==t)];r=J.T[(J.T.season==2026)&(J.T.week==w)&(J.T.team==t)]
        if not len(A) or not len(r):print('no result',w,t);continue
        r=r.iloc[0];k=2026*30+w;S=J.players(t,k,list(zip(A.player_id,A.player_display_name,A.position)));(pa,ca),(ya,yc)=J.vol(M,t,o,k,r.spr,r.total_line)
        yf=ya/(S.ts*S.ypt).sum()*S.ts.sum();cf=yc/max(.1,(S.cs*S.ypc).sum())*S.cs.sum();act=A.set_index('player_id');itd=max(.8,(r.total_line/2+r.spr/2-6)/7*.93)
        w_=(S.ts*pa*S.tdt).sum()+(S.cs*ca*S.tdc).sum()
        for x in S.itertuples():
            p=idx.get(nz(x.nm))
            if p is None:continue
            y=act.loc[x.id];td=(x.ts*pa*x.tdt+x.cs*ca*x.tdc)*itd/w_
            q=dict(w=w,nm=x.nm,pos=x.pos,m_ry=x.ts*pa*x.ypt*yf,m_rc=x.ts*pa*x.cr,m_cy=x.cs*ca*x.ypc*cf,m_td=td,m_py=pa*ya,m_pt=itd*.62,a_ry=y.receiving_yards,a_rc=y.receptions,a_cy=y.rushing_yards,a_td=y.receiving_tds+y.rushing_tds,a_py=y.passing_yards,a_pt=y.passing_tds,att=y.attempts,p_ry=yd(p['reception_yds'],'reception_yds') if 'reception_yds' in p else np.nan,p_rc=pm(p['receptions']) if 'receptions' in p else np.nan,p_cy=yd(p['rush_yds'],'rush_yds') if 'rush_yds' in p else np.nan,p_td=-log(1-min(.97,p['anytime_td']['p'])) if 'anytime_td' in p else np.nan,p_py=yd(p['pass_yds'],'pass_yds') if 'pass_yds' in p else np.nan,p_pt=pm(p['pass_tds']) if 'pass_tds' in p else np.nan)
            R.append(q)
D=pd.DataFrame(R);D.to_pickle('props.pkl');print(len(D),'player games')
for k,n in(('ry','rec yards'),('rc','catches'),('cy','rush yards'),('py','pass yards'),('pt','pass TD'),('td','rush/rec TD')):
    z=D[D['p_'+k].notna()];m,p,a=z['m_'+k],z['p_'+k],z['a_'+k]
    e=lambda v:(v-a).abs().mean() if k not in('td','pt') else ((v-a)**2).mean()
    print(f"{n:12s} n {len(z):4d} props {e(p):.3f} mine {e(m):.3f} blends",{w:round(e(w*p+(1-w)*m),3) for w in(.9,.8,.7,.5)},'avg: props',round(p.mean(),2),'mine',round(m.mean(),2),'real',round(a.mean(),2))
