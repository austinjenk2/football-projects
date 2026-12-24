import pandas as pd,numpy as np
N='data/'
C=['game_id','play_id','season','week','season_type','home_team','away_team','posteam','defteam','posteam_type','game_half','qtr','down','ydstogo','yardline_100','goal_to_go','half_seconds_remaining','game_seconds_remaining','quarter_seconds_remaining','posteam_timeouts_remaining','defteam_timeouts_remaining','score_differential','posteam_score','defteam_score','posteam_score_post','defteam_score_post','ep','epa','wp','vegas_wp','wpa','play_type','pass','rush','yards_gained','penalty','qb_kneel','qb_spike','field_goal_attempt','field_goal_result','kick_distance','punt_attempt','punt_blocked','two_point_attempt','two_point_conv_result','extra_point_attempt','extra_point_result','kickoff_attempt','return_yards','touchdown','td_team','safety','interception','fumble_lost','fourth_down_converted','fourth_down_failed','third_down_converted','third_down_failed','first_down','result','spread_line','home_opening_kickoff','drive','fixed_drive','success','desc','sp','roof','penalty_team','timeout','drive_start_yard_line','play_clock','order_sequence','touchback']
D=[]
for y in range(2018,2027):
    import os
    f=N+f'pbp_{y}.csv.gz'
    D.append(pd.read_csv(f,low_memory=False,usecols=lambda c:c in C))
d=pd.concat(D,ignore_index=True).sort_values(['game_id','play_id'],kind='stable').reset_index(drop=True)
if 'order_sequence' in d: d=d.sort_values(['game_id','order_sequence'],kind='stable').reset_index(drop=True)
# next score in the half
sc=[];pl=d.touchdown.eq(1)
ev=np.full(len(d),None,object)
td=d.touchdown.eq(1)&d.td_team.notna();ev[td]='TD';who=np.where(td,d.td_team,None)
fg=d.field_goal_result.eq('made');ev[fg]='FG';who=np.where(fg,d.posteam,who)
sf=d.safety.eq(1);ev[sf]='SF';who=np.where(sf,d.defteam,who)
d['ev']=ev;d['evw']=who
g=d.groupby(['game_id','game_half'])
d['nx']=g.ev.bfill();d['nxw']=g.evw.bfill()
own=d.nxw==d.posteam
d['cls']=np.select([d.nx.isna(),(d.nx=='TD')&own,(d.nx=='FG')&own,(d.nx=='SF')&own,(d.nx=='TD'),(d.nx=='FG'),(d.nx=='SF')],[6,0,1,2,3,4,5])
d['home']=(d.posteam==d.home_team)*1
d['margin']=np.where(d.home==1,d.result,-d.result);d['won']=np.where(d.margin>0,1.,np.where(d.margin<0,0.,.5))
d['spr']=np.where(d.home==1,d.spread_line,-d.spread_line)
d['ko2']=np.where(d.game_half=='Half1',np.where(d.home==1,1-d.home_opening_kickoff,d.home_opening_kickoff),0)
d.to_pickle('D.pkl');print(len(d),d.season.value_counts().to_dict(),d.home_opening_kickoff.describe())
print(d[d.season==2025][['spread_line','result']].corr())
# home_opening_kickoff meaning
k=d[(d.kickoff_attempt==1)].groupby('game_id').first();print(pd.crosstab(k.home_opening_kickoff,k.posteam==k.home_team))
