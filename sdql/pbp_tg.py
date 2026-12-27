import pandas as pd, subprocess, os
SP=os.path.dirname(os.path.abspath(__file__)); DL=SP+'/dl'
out=[]
for y in range(2015,2027):
    f=f'{DL}/pbp_{y}.parquet'
    if not os.path.exists(f):
        subprocess.run(['curl','-sS','-L','-o',f,f'https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.parquet','--max-time','600'],check=True)
    p=pd.read_parquet(f,columns=['season','week','season_type','game_id','posteam','defteam','play_type','epa','success','special_teams_play'])
    p=p[(p.season_type=='REG')&(p.play_type.isin(['pass','run']))&p.epa.notna()&(p.special_teams_play==0)]
    o=p.groupby(['season','week','game_id','posteam']).agg(off_epa_pbp=('epa','sum'),sr=('success','mean'),plays=('epa','size')).reset_index().rename(columns={'posteam':'team'})
    d=p.groupby(['season','week','game_id','defteam']).agg(def_epa_pbp=('epa','sum')).reset_index().rename(columns={'defteam':'team'})
    out.append(o.merge(d,on=['season','week','game_id','team'])); print(y,len(out[-1]),flush=True)
    if y<2026: os.remove(f)
pd.concat(out).to_pickle(SP+'/pbp_teamgame.pkl'); pd.concat(out).to_csv(SP+'/pbp_teamgame.csv',index=False); print('DONE')
