"""One small file per week with every play of every game, for the replay page."""
import pandas as pd,numpy as np,json,os,sys
g=pd.read_csv('d/games.csv').set_index('game_id');OUT='r';os.makedirs(OUT,exist_ok=True)
C=['game_id','order_sequence','season','week','season_type','home_team','away_team','posteam','defteam','qtr','down','ydstogo','yardline_100','quarter_seconds_remaining','posteam_timeouts_remaining','defteam_timeouts_remaining','posteam_score','defteam_score','total_home_score','total_away_score','play_type','yards_gained','penalty','penalty_team','penalty_yards','first_down','field_goal_result','kick_distance','two_point_conv_result','extra_point_result','touchdown','td_team','safety','interception','fumble_lost','complete_pass','sack','qb_scramble','pass_location','run_location','passer_player_name','receiver_player_name','rusher_player_name','kicker_player_name','passer_player_id','qb_dropback','home_opening_kickoff','air_yards','fixed_drive','two_point_attempt','passer','rusher','receiver']
idx=[]
for y in range(2016,2027):
    d=pd.read_csv(f'd/pbp_{y}.csv.gz',low_memory=False,usecols=lambda c:c in C).sort_values(['game_id','order_sequence'],kind='stable')
    for wk,W in d.groupby('week'):
        F=[]
        for gid,p in W.groupby('game_id',sort=False):
            if gid not in g.index or pd.isna(g.loc[gid].home_score):continue
            m=g.loc[gid];h,a=p.home_team.iloc[0],p.away_team.iloc[0];N=[];ix={}
            def nm(x):
                if not isinstance(x,str):return -1
                if x not in ix:ix[x]=len(N);N.append(x)
                return ix[x]
            P=[];st={h:None,a:None};last={h:[],a:[]}
            for r in p.itertuples():
                ty=r.play_type;tr=isinstance(r.extra_point_result,str) or isinstance(r.two_point_conv_result,str)
                retTD=ty=='kickoff' and r.touchdown==1
                if tr:t='T'
                elif retTD:t='K'
                elif pd.isna(r.down):continue
                else:t={'run':'R','pass':'P','punt':'U','field_goal':'F','no_play':'E','qb_kneel':'R','qb_spike':'P'}.get(ty)
                if t is None or (t=='E' and r.penalty!=1) or not isinstance(r.posteam,str):continue
                off=0 if r.posteam==h else 1;y_=0 if pd.isna(r.yards_gained) else int(r.yards_gained);res='';who=qb=-1;fl=0
                if t=='T':
                    if isinstance(r.extra_point_result,str):res='K1' if r.extra_point_result=='good' else 'K0'
                    else:res='T1' if r.two_point_conv_result=='success' else 'T0'
                    y_=0
                elif t=='P' or (t=='R' and r.qb_scramble==1):
                    t='P';res='S' if r.sack==1 else 'X' if r.qb_scramble==1 else 'I' if r.interception==1 else 'C' if r.complete_pass==1 else 'N'
                    qb=nm(r.passer if isinstance(r.passer,str) else r.rusher);who=nm(r.receiver_player_name) if res in 'CNI' else qb
                    if r.fumble_lost==1:fl|=4
                elif t=='R':
                    who=nm(r.rusher_player_name)
                    if r.fumble_lost==1:fl|=4
                    if ty=='qb_kneel':res='Z'
                elif t=='F':res='G' if r.field_goal_result=='made' else 'M';who=nm(r.kicker_player_name);y_=0 if pd.isna(r.kick_distance) else int(r.kick_distance)
                elif t=='U':y_=0
                elif t=='E':res='B' if r.first_down==1 else 'A';y_=0 if pd.isna(r.penalty_yards) else int(r.penalty_yards)*(-1 if r.penalty_team==r.posteam else 1)
                if r.touchdown==1 and t!='T':fl|=8 if r.td_team==r.posteam else 16
                if r.safety==1:fl|=32
                bk=[len(last[x])>=2 and st[x] and last[x][-1]!=st[x] and last[x][-2]!=st[x] for x in(r.posteam,r.defteam)];fl|=(1 if bk[0] else 0)|(2 if bk[1] else 0)
                if r.qb_dropback==1 and isinstance(r.passer_player_id,str):
                    st[r.posteam]=st[r.posteam] or r.passer_player_id;last[r.posteam].append(r.passer_player_id)
                d3={'left':0,'middle':1,'right':2}.get(r.pass_location if t=='P' else r.run_location if t=='R' else None,3)
                sc=lambda v,dflt:dflt if pd.isna(v) else int(v)
                sa,sb=(sc(r.posteam_score,0),sc(r.defteam_score,0))[::1 if off==0 else -1];ta,tb=(sc(r.posteam_timeouts_remaining,3),sc(r.defteam_timeouts_remaining,3))[::1 if off==0 else -1]
                if t in 'TK':dn,ds,yl=1,2,2
                else:dn,ds,yl=int(r.down),int(r.ydstogo),int(r.yardline_100)
                P.append([off,min(int(r.qtr),9),int(r.quarter_seconds_remaining),dn,ds,yl,t+res,y_,qb,who,d3,sa,sb,ta,tb,fl,0 if pd.isna(r.air_yards) else int(r.air_yards)])
            if len(P)<60:continue
            hk=p.home_opening_kickoff.iloc[0]
            F.append({'id':gid,'a':h,'b':a,'d':m.gameday,'sp':None if pd.isna(m.spread_line) else float(m.spread_line),'tl':None if pd.isna(m.total_line) else float(m.total_line),'k2':0 if hk==0 else 1,'fs':[int(m.home_score),int(m.away_score)],'po':0 if m.game_type=='REG' else 1,'n':N,'p':P})
            idx.append([gid,h,a,int(m.home_score),int(m.away_score),m.gameday,m.game_type])
        json.dump(F,open(f'{OUT}/{y}-{wk}.json','w'),separators=(',',':'))
json.dump(idx,open(f'{OUT}/index.json','w'),separators=(',',':'));print(len(idx),'games')
