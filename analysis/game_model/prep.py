import pandas as pd,numpy as np
C=['game_id','play_id','order_sequence','season','week','season_type','home_team','away_team','posteam','defteam','game_half','qtr','down','ydstogo','yardline_100','half_seconds_remaining','game_seconds_remaining','quarter_seconds_remaining','posteam_timeouts_remaining','defteam_timeouts_remaining','score_differential','posteam_score','defteam_score','total_home_score','total_away_score','ep','epa','wp','vegas_wp','vegas_home_wp','play_type','pass','rush','qb_dropback','yards_gained','penalty','qb_kneel','qb_spike','field_goal_attempt','field_goal_result','kick_distance','two_point_conv_result','extra_point_result','kickoff_attempt','touchdown','td_team','safety','interception','fumble_lost','result','spread_line','total_line','home_opening_kickoff','fixed_drive','success','passer_player_id','receiver_player_id','rusher_player_id','fourth_down_converted','roof']
D=[]
for y in range(2006,2027):
    x=pd.read_csv(f'd/pbp_{y}.csv.gz',low_memory=False,usecols=lambda c:c in C);D.append(x)
d=pd.concat(D,ignore_index=True).sort_values(['game_id','order_sequence'],kind='stable').reset_index(drop=True)
ev=np.full(len(d),None,object);td=d.touchdown.eq(1)&d.td_team.notna();ev[td]='TD';who=np.where(td,d.td_team,None)
fg=d.field_goal_result.eq('made');ev[fg]='FG';who=np.where(fg,d.posteam,who);sf=d.safety.eq(1);ev[sf]='SF';who=np.where(sf,d.defteam,who)
d['ev']=ev;d['evw']=who;g=d.groupby(['game_id','game_half']);d['nx']=g.ev.bfill();d['nxw']=g.evw.bfill();own=d.nxw==d.posteam
d['cls']=np.select([d.nx.isna(),(d.nx=='TD')&own,(d.nx=='FG')&own,(d.nx=='SF')&own,(d.nx=='TD'),(d.nx=='FG'),(d.nx=='SF')],[6,0,1,2,3,4,5])
d=d.drop(columns=['ev','evw','nx','nxw'])
d['home']=(d.posteam==d.home_team)*1;d['margin']=np.where(d.home==1,d.result,-d.result);d['won']=np.where(d.margin>0,1.,np.where(d.margin<0,0.,.5))
d['spr']=np.where(d.home==1,d.spread_line,-d.spread_line)
d['ko2']=np.where(d.game_half=='Half1',np.where(d.home==1,1-d.home_opening_kickoff,d.home_opening_kickoff),0)
# starter no longer throwing: the last two dropbacks were by someone other than the first passer
db=d[(d.qb_dropback==1)&d.passer_player_id.notna()][['game_id','posteam','passer_player_id']].copy();f=db.groupby(['game_id','posteam']).passer_player_id.transform('first')
db['x']=(db.passer_player_id!=f)*1;db['b']=db.groupby(['game_id','posteam']).x.transform(lambda v:v.rolling(2,min_periods=1).min())
for side,t in(('qo','posteam'),('qd','defteam')):
    k=pd.MultiIndex.from_frame(d[['game_id',t]]);s=pd.Series(np.nan,index=d.index)
    m=pd.Series(db.b.values,index=db.index)
    for col in('home_team','away_team'):
        q=db[db.posteam==d.loc[db.index,col]];z=pd.Series(np.nan,index=d.index);z.loc[q.index]=q.b;z=z.groupby(d.game_id).transform(lambda v:v.shift(1).ffill()).fillna(0)
        s=np.where(d[t]==d[col],z,s)
    d[side]=np.nan_to_num(s.astype(float))
d.to_pickle('D.pkl');print(len(d),d.groupby('season').vegas_wp.apply(lambda v:v.notna().mean()).round(2).to_dict(),d.spread_line.isna().mean(),d.total_line.isna().mean());print(d.groupby('season')[['qo','qd']].mean().round(3).tail(4))
