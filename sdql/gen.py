import pandas as pd, numpy as np, glob, math, sys, os, re, warnings, itertools; warnings.filterwarnings('ignore')
SP=os.path.dirname(os.path.abspath(__file__)); DL=SP+'/dl'
SEASON=2026; WEEK=int(sys.argv[1]) if len(sys.argv)>1 else 9; SNAP=os.environ.get('SNAP','')
WLO=max(1,WEEK-3); WHI=min(18,WEEK+3)
if os.environ.get('WINDOW'): WLO,WHI=[int(v) for v in os.environ['WINDOW'].split('-')]
WIN=f"{WLO}–{WHI}"
OUT=f'{SP}/week{WEEK}'; os.makedirs(OUT,exist_ok=True)
# ---------------- data ----------------
g=pd.read_csv(DL+'/nv_games.csv',low_memory=False); g=g[(g.season>=2015)&(g.game_type=='REG')].copy()
RETRACT={'ATL97','ARI00','DAL00','HOU00','IND00','LAX01','MIN01','LV01'}
g.loc[(g.roof.isna()|(g.roof==''))&g.stadium_id.isin(RETRACT),'roof']='closed'
ap=pd.read_csv(os.path.join(SP,'..','data','airports.csv'))
ap=pd.concat([ap,pd.DataFrame([['OAK','OAK',37.72,-122.22,-3],['SD','SAN',32.73,-117.19,-3],['STL','STL',38.75,-90.37,-1]],columns=ap.columns)]).set_index('team')
def hav(a,b):
    la1,lo1=ap.loc[a,['latitude','longitude']]; la2,lo2=ap.loc[b,['latitude','longitude']]; p=math.pi/180
    x=0.5-math.cos((la2-la1)*p)/2+math.cos(la1*p)*math.cos(la2*p)*(1-math.cos((lo2-lo1)*p))/2; return 3958.8*2*math.asin(math.sqrt(x))
st=pd.concat([pd.read_csv(f,low_memory=False) for f in sorted(glob.glob(DL+'/stats_team_week_*.csv'))]); st=st[st.season_type=='REG'].copy()
st['to']=st.passing_interceptions.fillna(0)+st.sack_fumbles_lost.fillna(0)+st.rushing_fumbles_lost.fillna(0)+st.receiving_fumbles_lost.fillna(0)
st['yds']=st.passing_yards.fillna(0)+st.rushing_yards.fillna(0)
st=st[['season','week','team','passing_epa','to','yds','rushing_yards']]
pb=(pd.read_pickle(SP+'/pbp_teamgame.pkl') if os.path.exists(SP+'/pbp_teamgame.pkl') else pd.read_csv(SP+'/pbp_teamgame.csv'))[['season','week','team','off_epa_pbp','def_epa_pbp','sr']]
def slot_of(weekday,hour):
    if weekday=='Thursday' and hour>=19: return 'Thursday night'
    if weekday=='Monday' and hour>=19: return 'Monday night'
    if weekday=='Sunday' and hour>=20: return 'Sunday night'
    if weekday=='Sunday': return 'Sunday afternoon'
    if weekday=='Saturday': return 'Saturday'
    return str(weekday)
rows=[]
for _,r in g.iterrows():
    hour=int(str(r.gametime).split(':')[0]) if pd.notna(r.gametime) else 13
    for side in ['home','away']:
        o='away' if side=='home' else 'home'; t=r[side+'_team']; op=r[o+'_team']; neutral=(r.location=='Neutral') or (hour<=9)
        tl=-r.spread_line if side=='home' else r.spread_line
        rows.append(dict(game_id=r.game_id,season=r.season,week=r.week,team=t,opp=op,home=(side=='home'),neutral=neutral,gameday=r.gameday,weekday=r.weekday,gametime=r.gametime,
            score=r[side+'_score'],opp_score=r[o+'_score'],line=tl,total_line=r.total_line,rest=r[side+'_rest'],opp_rest=r[o+'_rest'],roof=r.roof,dv=(r.div_game==1),
            slot=slot_of(r.weekday,hour),ml=r[side+'_moneyline'],
            miles=0 if (side=='home' and not neutral) else hav(t,op), tzd=0 if side=='home' else (ap.loc[t,'time_zone']-ap.loc[op,'time_zone'])))
d=pd.DataFrame(rows).merge(st,on=['season','week','team'],how='left').merge(pb,on=['season','week','team'],how='left')
d['tz']=d.tzd.abs(); d['margin']=d.score-d.opp_score; d['cover']=np.where(d.margin.isna(),np.nan,np.sign(d.margin+d.line)); d['total_pts']=d.score+d.opp_score
d['ou']=np.where(d.total_pts.isna(),np.nan,np.sign(d.total_pts-d.total_line)); d['win']=np.sign(d.margin); d['fav']=d.line<0; d['dog']=d.line>0
d['prime']=d.slot.isin(['Thursday night','Monday night','Sunday night']); d['dome']=d.roof.isin(['dome','closed']); d['net_epa']=d.off_epa_pbp-d.def_epa_pbp; d['rest_edge']=d.rest-d.opp_rest
d=d.sort_values(['team','season','week']).reset_index(drop=True); grp=d.groupby(['team','season'])
for c in ['score','opp_score','margin','cover','win','off_epa_pbp','def_epa_pbp','net_epa','sr','to','yds','home','prime','ou','line','fav','dog','rest','dv','slot','week','opp']:
    d['last_'+c]=grp[c].shift(1)
for c in ['home','dv','prime','line','fav','dog','rest','opp','slot','week']: d['next_'+c]=grp[c].shift(-1)
d['wins_before']=grp.win.transform(lambda s:(s==1).shift(1).fillna(0).cumsum()); d['losses_before']=grp.win.transform(lambda s:(s==-1).shift(1).fillna(0).cumsum())
ol=d[['season','week','team','last_win','last_margin','last_cover','last_ou','last_score','last_opp_score','last_home','last_to','last_fav','last_dog','last_off_epa_pbp','miles','next_rest','next_home','next_prime']].copy()
ol.columns=['season','week','opp']+['opp_'+c for c in ol.columns[3:]]
d=d.merge(ol,on=['season','week','opp'],how='left')
d['second_home']=d.home&(d.last_home==True); d['second_road']=(~d.home)&(d.last_home==False)
H=d[(d.season<=2025)&(d.cover.notna())&(d.week>=WLO)&(d.week<=WHI)].copy()
HA=d[(d.season<=2025)&(d.cover.notna())].copy()
cur=d[(d.season==SEASON)&(d.week==WEEK)].copy()
# ---------------- traits ----------------
T={
 'TO ≤1 last':lambda x:x.last_to<=1,'TO ≥3 last':lambda x:x.last_to>=3,'scored ≤21 last':lambda x:x.last_score<=21,'scored ≥30 last':lambda x:x.last_score>=30,'scored 27–33 last':lambda x:(x.last_score>=27)&(x.last_score<=33),
 'allowed ≤21 last':lambda x:x.last_opp_score<=21,'allowed ≥27 last':lambda x:x.last_opp_score>=27,'allowed ≥30 last':lambda x:x.last_opp_score>=30,
 'off yards ≤300 last':lambda x:x.last_yds<=300,'off yards ≥400 last':lambda x:x.last_yds>=400,'off EPA ≤0 last':lambda x:x.last_off_epa_pbp<=0,'off EPA ≥ +8 last':lambda x:x.last_off_epa_pbp>=8,
 'def EPA allowed ≤ −5 last':lambda x:x.last_def_epa_pbp<=-5,'def EPA allowed ≥ +10 last':lambda x:x.last_def_epa_pbp>=10,'net EPA ≥ +10 last':lambda x:x.last_net_epa>=10,'net EPA ≤ −10 last':lambda x:x.last_net_epa<=-10,
 'success rate ≤ .40 last':lambda x:x.last_sr<=.40,'success rate ≥ .50 last':lambda x:x.last_sr>=.50,'won last despite off EPA ≤ −1':lambda x:(x.last_win==1)&(x.last_off_epa_pbp<=-1),
 'off a win':lambda x:x.last_win==1,'off a loss':lambda x:x.last_win==-1,'off a 1-score win':lambda x:(x.last_win==1)&(x.last_margin<=8),'off a 1-score loss':lambda x:(x.last_win==-1)&(x.last_margin>=-8),
 'off a win by 14+':lambda x:x.last_margin>=14,'off a win by 20+':lambda x:x.last_margin>=20,'off a loss by 14+':lambda x:x.last_margin<=-14,'off an upset win as dog':lambda x:(x.last_win==1)&(x.last_dog==True),'off a loss as favorite':lambda x:(x.last_win==-1)&(x.last_fav==True),
 'off a cover':lambda x:x.last_cover==1,'off an ATS miss':lambda x:x.last_cover==-1,'off a home game':lambda x:x.last_home==True,'off a road game':lambda x:x.last_home==False,'off a prime-time game':lambda x:x.last_prime==True,'off a division game':lambda x:x.last_dv==True,
 '2nd straight home game':lambda x:x.second_home,'2nd straight road game':lambda x:x.second_road,'equal rest':lambda x:x.rest_edge==0,'rest edge ≥3 days':lambda x:x.rest_edge>=3,'rest deficit ≥3 days':lambda x:x.rest_edge<=-3,
 'long rest (≥10 days)':lambda x:(x.rest>=10)&(x.rest<13),'short week':lambda x:x.rest<=5,'off a bye':lambda x:x.rest>=13,'opponent off a bye':lambda x:x.opp_rest>=13,
 'opponent off a win':lambda x:x.opp_last_win==1,'opponent off a loss':lambda x:x.opp_last_win==-1,'opponent off a cover':lambda x:x.opp_last_cover==1,'opponent off an ATS miss':lambda x:x.opp_last_cover==-1,'opponent off a win by 20+':lambda x:x.opp_last_margin>=20,'opponent off a loss by 14+':lambda x:x.opp_last_margin<=-14,
 'opponent allowed ≥27 last':lambda x:x.opp_last_opp_score>=27,'opponent scored ≤13 last':lambda x:x.opp_last_score<=13,'opponent TO ≥3 last':lambda x:x.opp_last_to>=3,'opponent off an upset win as dog':lambda x:(x.opp_last_win==1)&(x.opp_last_dog==True),
 'both off a win':lambda x:(x.last_win==1)&(x.opp_last_win==1),'both off a loss':lambda x:(x.last_win==-1)&(x.opp_last_win==-1),
 'trip 200–1000 mi':lambda x:(~x.home)&(x.miles>=200)&(x.miles<=1000),'trip ≥1000 mi':lambda x:(~x.home)&(x.miles>=1000),'short trip <200 mi':lambda x:(~x.home)&(x.miles<200),'0 time zones':lambda x:(~x.home)&(x.tz==0),'2+ time zones':lambda x:(~x.home)&(x.tz>=2),
 'host of a short-trip visitor (<200 mi)':lambda x:(x.home)&(x.opp_miles<200),'host of a visitor off 2+ time zones':lambda x:(x.home)&(x.tz>=2),
 'next game is home':lambda x:x.next_home==True,'next game is road':lambda x:x.next_home==False,'next game is home non-division':lambda x:(x.next_home==True)&(x.next_dv==False),'next game is road non-division':lambda x:(x.next_home==False)&(x.next_dv==False),'next game is division':lambda x:x.next_dv==True,'next game is prime time':lambda x:x.next_prime==True,'bye next week':lambda x:x.next_rest>=13,
 'off a loss as home favorite':lambda x:(x.last_win==-1)&(x.last_fav==True)&(x.last_home==True),'off a win as home favorite':lambda x:(x.last_win==1)&(x.last_fav==True)&(x.last_home==True),
 'off a loss as road favorite':lambda x:(x.last_win==-1)&(x.last_fav==True)&(x.last_home==False),'off a win as road favorite':lambda x:(x.last_win==1)&(x.last_fav==True)&(x.last_home==False),
 'off a loss as a dog':lambda x:(x.last_win==-1)&(x.last_dog==True),'off a win as road dog':lambda x:(x.last_win==1)&(x.last_dog==True)&(x.last_home==False),
 'off a loss as fav vs division opp':lambda x:(x.last_win==-1)&(x.last_fav==True)&(x.last_dv==True),'off a win as fav vs division opp':lambda x:(x.last_win==1)&(x.last_fav==True)&(x.last_dv==True),
 'favored by 3+ last week':lambda x:x.last_line<=-3,'favored by 7+ last week':lambda x:x.last_line<=-7,'dog of 3+ last week':lambda x:x.last_line>=3,'dog of 7+ last week':lambda x:x.last_line>=7,
 'favorite last week, dog now':lambda x:(x.last_fav==True)&x.dog,'dog last week, favorite now':lambda x:(x.last_dog==True)&x.fav,
 'line moved toward team 3+ vs last week':lambda x:(x.last_line-x.line)>=3,'line moved against team 3+ vs last week':lambda x:(x.line-x.last_line)>=3,
 'opponent has bye next week':lambda x:x.opp_next_rest>=13,'both off a bye':lambda x:(x.rest>=13)&(x.opp_rest>=13),'both have bye next week':lambda x:(x.next_rest>=13)&(x.opp_next_rest>=13),
 'off a bye, opponent not':lambda x:(x.rest>=13)&(x.opp_rest<13),'opponent off a bye, team not':lambda x:(x.opp_rest>=13)&(x.rest<13),
 'bye next week, opponent not':lambda x:(x.next_rest>=13)&(x.opp_next_rest<13),'opponent bye next week, team not':lambda x:(x.opp_next_rest>=13)&(x.next_rest<13),
 'rest edge ≥6 days':lambda x:x.rest_edge>=6,'rest deficit ≥6 days':lambda x:x.rest_edge<=-6,
 'off a bye after a loss':lambda x:(x.rest>=13)&(x.last_win==-1),'off a bye after a win':lambda x:(x.rest>=13)&(x.last_win==1),
 'opponent off a bye after a loss':lambda x:(x.opp_rest>=13)&(x.opp_last_win==-1),'opponent off a bye after a win':lambda x:(x.opp_rest>=13)&(x.opp_last_win==1),
 'undefeated entering':lambda x:(x.losses_before==0)&(x.week>=3),'winless entering':lambda x:(x.wins_before==0)&(x.week>=3),'outdoors':lambda x:~x.dome,'dome':lambda x:x.dome,
}
TRAVEL={'trip 200–1000 mi','trip ≥1000 mi','short trip <200 mi','0 time zones','2+ time zones','host of a short-trip visitor (<200 mi)','host of a visitor off 2+ time zones'}
def tt(x,k):
    v=T[k](x)
    return pd.Series(v,index=x.index).fillna(False).astype(bool)
def bucket(line):
    a=abs(line); s='+' if line>0 else '−'
    if a<=3: return f"{s}1 to {s}3"
    if a<=6.5: return f"{s}3.5 to {s}6.5"
    if a<=9.5: return f"{s}7 to {s}9.5"
    return f"{s}10 or more"
def bmask(x,line):
    a=abs(line); la=x.line.abs()
    if a<=3: m=la<=3
    elif a<=6.5: m=(la>=3.5)&(la<=6.5)
    elif a<=9.5: m=(la>=7)&(la<=9.5)
    else: m=la>=10
    return m&(np.sign(x.line)==np.sign(line))
def rec(x):
    w=int((x.cover==1).sum()); l=int((x.cover==-1).sum()); p=int((x.cover==0).sum()); n=w+l; return w,l,p,(w/n if n else np.nan),n
def wlp(w,l,p): return f"{w}–{l}–{p}" if p else f"{w}–{l}"
def ourec(x):
    o=int((x.ou==1).sum()); u=int((x.ou==-1).sum()); n=o+u; return o,u,(o/n if n else np.nan),n
def sline(v): return f"{v:+.1f}".replace('-','−')
def fnum(v,dec=1): return ('' if pd.isna(v) else f"{v:+.{dec}f}".replace('-','−'))
def anchors(s):
    site='home' if s.home else 'road'; role='favorite' if s.fav else 'dog'; rs='fav' if s.fav else 'dog'; b=bucket(s.line); slot=s.slot
    base=(H.fav if s.fav else H.dog); sitem=base&(H.home==s.home)&~H.neutral; A=[]; PRIME=slot in ('Thursday night','Sunday night','Monday night')
    if s.neutral:
        A.append((f"{role} (all sites)",base)); A.append((f"{rs} {b} (all sites)",base&bmask(H,s.line)))
        if PRIME: A.append((f"{slot} {role} (all sites)",base&(H.slot==slot)))
        if s.dv: A.append((f"division {role} (all sites)",base&H.dv))
        return A
    A.append((f"{site} {role}",sitem))
    if PRIME: A.append((f"{slot} {site} {role}",sitem&(H.slot==slot)))
    if s.dv: A.append((f"division {site} {role}",sitem&H.dv))
    A.append((f"{site} {rs} {b}",sitem&bmask(H,s.line)))
    if s.dv: A.append((f"division {site} {rs} {b}",sitem&H.dv&bmask(H,s.line)))
    if s.dv and PRIME: A.append((f"{slot} division {site} {role}",sitem&(H.slot==slot)&H.dv))
    if PRIME: A.append((f"{slot} {rs} {b}",base&(H.slot==slot)&bmask(H,s.line)))
    seen={}; outA=[]
    for k,m in A:
        key=frozenset(H.index[m])
        if key in seen: continue
        seen[key]=k; outA.append((k,m))
    return outA
def true_traits(s):
    row=pd.DataFrame([s]); out=[]
    for k in T:
        if s.neutral and k in TRAVEL: continue
        try:
            if bool(tt(row,k).iloc[0]): out.append(k)
        except Exception: pass
    return out
def md_table(cols,rows):
    return "| "+" | ".join(cols)+" |\n|"+"|".join(['---']*len(cols))+"|\n"+"\n".join("| "+" | ".join(str(c) for c in r)+" |" for r in rows)
CITY={'Tottenham Hotspur Stadium':'London','Wembley Stadium':'London','Allianz Arena':'Munich','FC Bayern Munich Stadium':'Munich','Deutsche Bank Park':'Frankfurt','Estadio Azteca':'Mexico City','Estadio Banorte':'Mexico City','Croke Park':'Dublin','Bernabeu':'Madrid','Stade de France':'Paris','Olympic Stadium':'Berlin','Corinthians Arena':'São Paulo','Accor Stadium':'Melbourne'}
# ---------------- per game ----------------
games=g[(g.season==SEASON)&(g.week==WEEK)].sort_values(['gameday','gametime'])
index_rows=[]; chapters=[]; nolines=[]
for _,gm in games.iterrows():
    if pd.isna(gm.spread_line) or pd.isna(gm.total_line):
        nolines.append(f"{gm.away_team} at {gm.home_team}"); index_rows.append([gm.gameday,gm.weekday,f"{gm.away_team} at {gm.home_team}",'no line yet','—','—']); continue
    a=cur[(cur.game_id==gm.game_id)&(~cur.home)].iloc[0]; h=cur[(cur.game_id==gm.game_id)&(cur.home)].iloc[0]
    A,Hm=gm.away_team,gm.home_team; md=[]; P=md.append
    P(f"# {A} at {Hm} · {gm.weekday} {gm.gameday} {gm.gametime} ET · Week {WEEK} {SEASON}\n")
    P(f"League-wide only. Window: weeks {WIN}, 2015–2025 (rolling, three weeks either side of week {WEEK}). n ≥ 10. No team streaks. No half-EPA. Lines from nflverse games.csv (snapshot {SNAP}). Scores and team-week stats through Week {WEEK-1}; EPA from play-by-play.\n")
    tzs=int(a.tzd); tzw='' if tzs==0 else (f", {abs(tzs)} time zone{'s' if abs(tzs)>1 else ''} {'west' if tzs>0 else 'east'}")
    trip=f"Trip: {A}→{Hm} {a.miles:.0f} mi{tzw if tzw else ', 0 time zones'}." if not a.neutral else f"Neutral site ({CITY.get(gm.stadium,gm.stadium)}). Home and road are stripped on this game: anchors are favorite/dog at any site, travel cuts off."
    roof=gm.roof if isinstance(gm.roof,str) and gm.roof else 'outdoors'
    P(f"<span class=line>Line:</span> {A} {sline(a.line)} / {Hm} {sline(h.line)}, total {gm.total_line}. {trip} Rest: {A} {int(a.rest)} days, {Hm} {int(h.rest)} days. Roof: {roof}.\n")
    P("## 1. Season boxes\n")
    lg=d[(d.season==SEASON)&(d.week<WEEK)&(d.team.isin([A,Hm]))&(d.score.notna())].sort_values(['team','week'])
    lg=pd.concat([lg[lg.team==A],lg[lg.team==Hm]]); rows=[]; ii=lambda v:'' if pd.isna(v) else int(v)
    for _,r in lg.iterrows():
        rows.append([int(r.week),r.team,('H vs ' if r.home else 'A at ')+r.opp,f"{int(r.score)}–{int(r.opp_score)}",sline(r.line),'cover' if r.cover==1 else 'miss' if r.cover==-1 else 'push',ii(r.yds),ii(r.rushing_yards),fnum(r.passing_epa),fnum(r.off_epa_pbp),fnum(r.def_epa_pbp),('' if pd.isna(r.sr) else f"{r.sr:.2f}"),ii(r.to)])
    P(md_table(['Wk','Team','Spot','Score','Line','ATS','Off yds','Rush','Pass EPA','Off EPA','Def EPA allowed','SR','TO'],rows)+"\n")
    def lastline(s): return f"{s.team} off {fnum(s.last_off_epa_pbp)}, def allowed {fnum(s.last_def_epa_pbp)}, net {fnum(s.last_net_epa)}, SR {'—' if pd.isna(s.last_sr) else f'{s.last_sr:.2f}'}"
    def recs(t):
        x=lg[lg.team==t]; return f"{t} {int((x.win==1).sum())}–{int((x.win==-1).sum())}", f"{t} {int((x.cover==1).sum())}–{int((x.cover==-1).sum())}"+(f"–{int((x.cover==0).sum())}" if (x.cover==0).any() else '')
    def prior(s):
        if pd.isna(s.last_margin) or pd.isna(s.last_line): return f"{s.team}: prior game result not yet in the feed"
        role=('favorite' if s.last_fav else 'dog') if s.last_line!=0 else 'pick'
        return f"{s.team} was a {sline(s.last_line)} {'home' if s.last_home else 'road'} {role} vs {s.last_opp}{' (division)' if s.last_dv else ''} and {'won' if s.last_win==1 else 'lost'} by {abs(int(s.last_margin))}; now {sline(s.line)}, a move of {sline(s.line-s.last_line)} against the team's number"
    P(f"Last game EPA (PBP): {lastline(a)}. {lastline(h)}. Records: {recs(A)[0]}, {recs(Hm)[0]}. ATS: {recs(A)[1]}, {recs(Hm)[1]}.\n")
    P(f"Prior-week line: {prior(a)}. {prior(h)}.\n")
    P("## 2. Lookahead and rest\n")
    def look(s):
        if pd.isna(s.last_margin): return f"- {s.team}: last game result not yet in the feed. {int(s.rest)} days rest."
        res=('won' if s.last_win==1 else 'lost')+f" by {abs(int(s.last_margin))}"
        nxt=f"Week {int(s.next_week)}: {'home vs' if s.next_home else 'road at'} {s.next_opp}, {'division' if s.next_dv else 'non-division'}, {s.next_slot}." if pd.notna(s.next_week) else 'Bye next week.'
        return f"- {s.team}: last played week {int(s.last_week)} ({s.last_slot}, {'home' if s.last_home else 'road'}, {res}). {int(s.rest)} days rest. {nxt}"
    P(look(a)); P(look(h)); P("")
    stacks=[]
    for sec,s in [(3,h),(4,a)]:
        site='neutral site, ' if s.neutral else ('home ' if s.home else 'road '); role='favorite' if s.fav else 'dog'
        P(f"## {sec}. Sides — {s.team} {sline(s.line)}\n")
        if sec==4: P("Mirror of the chair above. Same games, other side.\n")
        P(f"<span class=team>{s.team} ({site}{role})</span>\n")
        P("Spot anchors (nested — the same games appear in more than one row; identical populations are collapsed below):\n")
        An=anchors(s); rows=[]
        for k,m in An:
            w,l,p,pc,n=rec(H[m]); rows.append([k,wlp(w,l,p),f"{100*pc:.1f}%",n])
        P(md_table(['Cut','ATS','Pct','n'],rows)+"\n")
        P("Conditionals on those anchors, ranked by distance from 50% scaled by n:\n")
        tr=true_traits(s); conds=[]; seen=set(); wide=[]
        for k,m in An:
            for t in tr:
                if t in ('outdoors','dome'): continue
                mm=m&tt(H,t); x=H[mm]; w,l,p,pc,n=rec(x)
                if n<10: continue
                key=frozenset(x.index)
                if key in seen: continue
                seen.add(key); conds.append((abs(pc-.5)*math.sqrt(n),f"{t}, {k}",wlp(w,l,p),f"{100*pc:.1f}%",n))
                if n>=300: wide.append(f"{t}, {k}")
        conds.sort(key=lambda z:-z[0])
        P(md_table(['Cut','ATS','Pct','n'],[c[1:] for c in conds[:34]])+"\n")
        if wide: P(f"Wide populations (n ≥ 300): {'; '.join(wide)}. They describe the spot, they do not select this game.\n")
        M={t:tt(H,t) for t in tr if t not in ('outdoors','dome')}
        def halves(x):
            a_=x[x.season<=2020]; b_=x[x.season>=2021]; wa,la,pa_,pa,na=rec(a_); wb,lb,pb_,pb,nb=rec(b_)
            return (f"{wlp(wa,la,pa_)} {100*pa:.0f}%" if na else '—'),(f"{wlp(wb,lb,pb_)} {100*pb:.0f}%" if nb else '—'),(na>=5 and nb>=5 and (pa-.5)*(pb-.5)>0)
        pairs=[]; seen2=set()
        for k,m in An:
            base_pc=rec(H[m])[3]
            for t1,t2 in itertools.combinations(M,2):
                mm=m&M[t1]&M[t2]; x=H[mm]; w,l,p,pc,n=rec(x)
                if n<20: continue
                key=frozenset(x.index)
                if key in seen2: continue
                seen2.add(key); h1,h2,agree=halves(x)
                pairs.append((abs(pc-base_pc)*math.sqrt(n),f"{t1} + {t2}, {k}",wlp(w,l,p),f"{100*pc:.1f}%",n,h1,h2,'yes' if agree else 'no',mm,pc-base_pc))
        pairs.sort(key=lambda z:-z[0])
        P("Second-order cuts (two traits on an anchor), ranked by distance from the anchor's own pct scaled by n; halves must agree for a 'yes':\n")
        P(md_table(['Cut','ATS','Pct','n','2015–20','2021–25','Halves agree'],[c[1:8] for c in pairs[:20]])+"\n")
        triples=[]; seen3=set()
        for c in pairs[:12]:
            mm0=c[8]; used=set(c[1].split(', ')[0].split(' + '))
            for t3 in M:
                if t3 in used: continue
                mm=mm0&M[t3]; x=H[mm]; w,l,p,pc,n=rec(x)
                if n<15: continue
                key=frozenset(x.index)
                if key in seen3 or key in seen2: continue
                seen3.add(key); h1,h2,agree=halves(x)
                triples.append((abs(pc-.5)*math.sqrt(n),f"{c[1].split(', ')[0]} + {t3}, {c[1].split(', ',1)[1]}",wlp(w,l,p),f"{100*pc:.1f}%",n,h1,h2,'yes' if agree else 'no'))
        triples.sort(key=lambda z:-z[0])
        if triples:
            P("Third-order cuts (a top pair plus one more trait), n ≥ 15:\n"); P(md_table(['Cut','ATS','Pct','n','2015–20','2021–25','Halves agree'],[c[1:8] for c in triples[:10]])+"\n")
        def lbk(line):
            if pd.isna(line) or line==0: return 'pick'
            a_=abs(line); sg='−' if line<0 else '+'
            return f"{sg}1 to {sg}4" if a_<=4 else f"{sg}4.5 to {sg}7" if a_<=7 else f"{sg}7.5 or more"
        def lbmask(x,line):
            if pd.isna(line) or line==0: return x.last_line==0
            a_=abs(line); la=x.last_line.abs()
            m=(la<=4) if a_<=4 else ((la>=4.5)&(la<=7)) if a_<=7 else (la>=7.5)
            return m&(np.sign(x.last_line)==np.sign(line))
        lsite='home' if s.last_home else 'road'; lrole='favorite' if s.last_fav else 'dog' if s.last_dog else 'pick'
        layers=[
          (f"last game: {lsite} {lrole}", lambda x:(x.last_home==s.last_home)&((x.last_fav==True) if s.last_fav else (x.last_dog==True) if s.last_dog else (x.last_line==0))),
          (f"last line {lbk(s.last_line)}", lambda x:lbmask(x,s.last_line)),
          (f"last opponent {'division' if s.last_dv else 'non-division'}", lambda x:x.last_dv==bool(s.last_dv)),
          (f"{'won' if s.last_win==1 else 'lost'} SU", lambda x:x.last_win==s.last_win),
          (f"{'covered' if s.last_cover==1 else 'missed ATS' if s.last_cover==-1 else 'pushed'}", lambda x:x.last_cover==s.last_cover),
          (f"this game {'division' if s.dv else 'non-division'}", lambda x:x.dv==bool(s.dv)),
          (f"{'short week' if s.rest<=5 else 'off a bye' if s.rest>=13 else 'normal rest'}", lambda x:(x.rest<=5) if s.rest<=5 else (x.rest>=13) if s.rest>=13 else ((x.rest>5)&(x.rest<13))),
          (f"next game {'home' if s.next_home else 'road'}" if pd.notna(s.next_home) else "next game unknown", lambda x:(x.next_home==s.next_home) if pd.notna(s.next_home) else pd.Series(True,index=x.index)),
        ]
        thisrole='favorite' if s.fav else 'dog'; thissite='neutral' if s.neutral else ('home' if s.home else 'road')
        def amask(x,withb):
            m=(x.fav if s.fav else x.dog)
            if not s.neutral: m=m&(x.home==s.home)&~x.neutral
            if withb: m=m&bmask(x,s.line)
            return m
        def hv(x):
            a_=x[x.season<=2020]; b_=x[x.season>=2021]; wa,la,pa_,pa,na=rec(a_); wb,lb,pb_,pb,nb=rec(b_)
            return (f"{wlp(wa,la,pa_)} {100*pa:.0f}%" if na else '—'),(f"{wlp(wb,lb,pb_)} {100*pb:.0f}%" if nb else '—'),(na>=5 and nb>=5 and (pa-.5)*(pb-.5)>0)
        def fm(x,f): return pd.Series(f(x),index=x.index).fillna(False).astype(bool)
        P(f"Prior-game chain for {s.team}, all weeks 2015–25, peeled in a fixed order (nothing selected). Anchor A carries this week's line bucket, anchor B does not. The weeks {WIN} column is the same cut inside the report window.\n")
        if pd.notna(s.last_margin):
          for tag,withb in [('A',True),('B',False)]:
            cum=amask(HA,withb); cumw=amask(H,withb); rows=[]
            lab=f"{thissite} {thisrole}{' '+bucket(s.line) if withb else ''} (all weeks)"
            x=HA[cum]; w,l,p,pc,n=rec(x); h1,h2,ag=hv(x); xw=H[cumw]; ww,lw,pw,pcw,nw=rec(xw)
            rows.append([f"chain {tag} L0",lab,wlp(w,l,p),f"{100*pc:.1f}%",n,h1,h2,'yes' if ag else 'no',f"{wlp(ww,lw,pw)} {100*pcw:.0f}%" if nw else '—'])
            for i,(ln,f) in enumerate(layers,1):
                cum=cum&fm(HA,f); cumw=cumw&fm(H,f); x=HA[cum]; w,l,p,pc,n=rec(x)
                if n<5: rows.append([f"chain {tag} L{i}",f"+ {ln}",wlp(w,l,p),'—',n,'—','—','—','—']); break
                h1,h2,ag=hv(x); xw=H[cumw]; ww,lw,pw,pcw,nw=rec(xw)
                rows.append([f"chain {tag} L{i}",f"+ {ln}",wlp(w,l,p),f"{100*pc:.1f}%",n,h1,h2,'yes' if ag else 'no',f"{wlp(ww,lw,pw)} {100*pcw:.0f}%" if nw else '—'])
            P(md_table(['Layer','Cut','ATS','Pct','n','2015–20','2021–25','Halves agree',f'Weeks {WIN}'],rows)+"\n")
            if tag=='A':
                drops=[]
                for j in range(6):
                    m=amask(HA,True)
                    for k2 in range(6):
                        if k2!=j: m=m&fm(HA,layers[k2][1])
                    x=HA[m]; w,l,p,pc,n=rec(x); h1,h2,ag=hv(x)
                    drops.append([f"without '{layers[j][0]}'",wlp(w,l,p),f"{100*pc:.1f}%" if n else '—',n,h1,h2,'yes' if ag else 'no'])
                m=amask(HA,False)
                for k2 in range(6): m=m&fm(HA,layers[k2][1])
                x=HA[m]; w,l,p,pc,n=rec(x); h1,h2,ag=hv(x); drops.append(["without this week's line bucket",wlp(w,l,p),f"{100*pc:.1f}%" if n else '—',n,h1,h2,'yes' if ag else 'no'])
                P("Drop-one on chain A through L6 (which layer is doing the work):\n"); P(md_table(['Cut','ATS','Pct','n','2015–20','2021–25','Halves agree'],drops)+"\n")
        cand=[(k,m) for k,m in An if rec(H[m])[4]>=10]; base_k,base_m=cand[-1] if cand else An[0]
        curm=base_m; chosen=[]; notadded=[]
        trs=[t for t in tr if t not in ('outdoors','dome')]+(['dome'] if s.dome else ['outdoors'])
        for _ in range(3):
            best=None; pc0=rec(H[curm])[3]
            for t in trs:
                if t in chosen: continue
                mm=curm&tt(H,t); n=rec(H[mm])[4]
                if n<10 or n==rec(H[curm])[4]: continue
                gap=abs(rec(H[mm])[3]-pc0)
                if best is None or gap>best[0]: best=(gap,t,mm)
            if best is None: break
            chosen.append(best[1]); curm=best[2]
        for t in trs:
            if t not in chosen: notadded.append(t)
        w,l,p,pc,n=rec(H[curm])
        stacks.append(f"- <span class=team>{s.team} {sline(s.line)}</span> — one population: {base_k}{''.join('; '+c for c in chosen)}. ATS {wlp(w,l,p)} ({100*pc:.1f}%, n={n}). Not added (n would fall under 10, or the trait does not narrow the population): {', '.join(notadded[:9])}….")
    tl=gm.total_line; P(f"## 5. Total {tl}\n"); hg=H[H.home]
    GT={('dome' if h.dome else 'outdoors'): ((lambda x: x.dome) if h.dome else (lambda x: ~x.dome))}
    if h.prime: GT[gm.weekday+' night']=(lambda x,sl=h.slot: x.slot==sl)
    if h.dv: GT['division game']=lambda x:x.dv
    if abs(h.line)<=3: GT['line within 3']=lambda x:x.line.abs()<=3
    if h.dog: GT['home dog']=lambda x:x.dog
    if h.fav and abs(h.line)>=7: GT['home favorite by 7+']=lambda x:x.fav&(x.line.abs()>=7)
    if a.miles<200 and not a.neutral: GT['visitor <200 mi']=lambda x:x.opp_miles<200
    if a.rest<=5 or h.rest<=5: GT['short week for a team']=lambda x:(x.rest<=5)|(x.opp_rest<=5)
    if a.rest>=13 or h.rest>=13: GT['a team off a bye']=lambda x:(x.rest>=13)|(x.opp_rest>=13)
    if h.rest>=13: GT['home off a bye']=lambda x:x.rest>=13
    if a.rest>=13: GT['visitor off a bye']=lambda x:x.opp_rest>=13
    if a.rest>=13 and h.rest>=13: GT['both off a bye']=lambda x:(x.rest>=13)&(x.opp_rest>=13)
    if (pd.notna(a.next_rest) and a.next_rest>=13) or (pd.notna(h.next_rest) and h.next_rest>=13): GT['a team has bye next week']=lambda x:(x.next_rest>=13)|(x.opp_next_rest>=13)
    if pd.notna(a.next_rest) and pd.notna(h.next_rest) and a.next_rest>=13 and h.next_rest>=13: GT['both have bye next week']=lambda x:(x.next_rest>=13)&(x.opp_next_rest>=13)
    if a.last_ou==1 and h.last_ou==1: GT['both teams went over last week']=lambda x:(x.last_ou==1)&(x.opp_last_ou==1)
    if a.last_ou==-1 and h.last_ou==-1: GT['both teams went under last week']=lambda x:(x.last_ou==-1)&(x.opp_last_ou==-1)
    if a.last_score>=27 and h.last_score>=27: GT['both scored 27+ last week']=lambda x:(x.last_score>=27)&(x.opp_last_score>=27)
    if a.last_opp_score>=27 and h.last_opp_score>=27: GT['both allowed 27+ last week']=lambda x:(x.last_opp_score>=27)&(x.opp_last_opp_score>=27)
    if a.last_score<=17 and h.last_score<=17: GT['both scored ≤17 last week']=lambda x:(x.last_score<=17)&(x.opp_last_score<=17)
    B={}; lo,hi=math.floor(tl)-2,math.floor(tl)+2; B[f"total {lo}–{hi}"]=lambda x,lo=lo,hi=hi:(x.total_line>=lo)&(x.total_line<=hi)
    if tl<44.5:
        c_=math.ceil(tl); B[f"total ≤{c_}"]=lambda x,c=c_:x.total_line<=c; B[f"total ≤{c_+1}"]=lambda x,c=c_:x.total_line<=c+1; B[f"total ≤{c_+3}"]=lambda x,c=c_:x.total_line<=c+3
    else:
        f_=math.floor(tl); B[f"total ≥{f_}"]=lambda x,f=f_:x.total_line>=f; B[f"total ≥{f_-2}"]=lambda x,f=f_:x.total_line>=f-2
    tc=[]; seen=set(); keys=list(GT); combos=[(k,) for k in keys]+[c for c in itertools.combinations(keys,2)]
    for cmb in combos:
        for bk in [None]+list(B):
            m=pd.Series(True,index=hg.index)
            for k in cmb: m&=pd.Series(GT[k](hg),index=hg.index).fillna(False).astype(bool)
            if bk: m&=pd.Series(B[bk](hg),index=hg.index).fillna(False).astype(bool)
            x=hg[m]; o,u,pc,n=ourec(x)
            if n<10: continue
            key=frozenset(x.index)
            if key in seen: continue
            seen.add(key); tc.append((abs(pc-.5)*math.sqrt(n),', '.join(list(cmb)+([bk] if bk else [])),f"{o}–{u}",f"{100*pc:.1f}%",n))
    tc.sort(key=lambda z:-z[0]); P(md_table(['Cut','Over–Under','Over pct','n'],[c[1:] for c in tc[:24]])+"\n")
    P("## 6. What does not apply\n")
    checks=[('2+ time-zone trip',lambda s:(not s.home) and s.tz>=2),('double-digit dog',lambda s:s.line>=10),('off a 10-point loss',lambda s:s.last_margin<=-10),('off a 20-point win',lambda s:s.last_margin>=20),
            ('2nd straight home game',lambda s:bool(s.second_home)),('2nd straight road game',lambda s:bool(s.second_road)),('bye next week',lambda s:pd.notna(s.next_rest) and s.next_rest>=13),('opponent has bye next week',lambda s:pd.notna(s.opp_next_rest) and s.opp_next_rest>=13),('off a bye',lambda s:s.rest>=13),('opponent off a bye',lambda s:s.opp_rest>=13),
            ('scored ≤10 last',lambda s:s.last_score<=10),('short week',lambda s:s.rest<=5),('trip ≥1000 mi',lambda s:(not s.home) and s.miles>=1000),('TO ≥3 last',lambda s:s.last_to>=3),
            ('undefeated entering',lambda s:s.losses_before==0),('winless entering',lambda s:s.wins_before==0)]
    for lab,f in checks:
        ap_=[s.team for s in (a,h) if f(s)]; P(f"- {lab}: {'applies to '+', '.join(ap_) if ap_ else 'no'}")
    P(""); P("## 7. Stack, without double-counting\n"); P("\n".join(stacks)); P("")
    P("Feeds: nflverse games.csv (lines, scores, rest), stats_team_week 2015–2026 (yards, pass EPA, TO), play_by_play 2015–2026 (off/def EPA, success rate), data/airports.csv (miles, zones).\n")
    fn=f"{SEASON}_{WEEK:02d}_{A}_{Hm}.md"; open(f"{OUT}/{fn}",'w').write("\n".join(md)); chapters.append("\n".join(md))
    index_rows.append([gm.gameday,gm.weekday,f"{A} at {Hm}",f"{A} {sline(a.line)}",gm.total_line,f"[{fn}]({fn})"])
idx=[f"# Week {WEEK} {SEASON} — SDQL-style reads\n",f"Window weeks {WIN}, 2015–2025 (rolling), league-wide, n ≥ 10. One file per game.\n",md_table(['Date','Day','Game','Line','Total','File'],index_rows),""]
open(f"{OUT}/index.md",'w').write("\n".join(idx))
# ---------------- HTML ----------------
import markdown
CSS="""<style>
@page{size:Letter;margin:0.6in 0.7in}
body{font-family:Helvetica,Arial,sans-serif;font-size:9.5pt;color:#111;line-height:1.35}
h1{font-size:15pt;margin:0 0 6px 0;padding-bottom:4px;border-bottom:2px solid #2a5db0}
h2{font-size:11.5pt;color:#2a5db0;margin:14px 0 6px 0}
.team{color:#d9731a;font-weight:bold}.line{color:#2e8b57;font-weight:bold}
table{border-collapse:collapse;width:100%;margin:4px 0 8px 0;font-size:8.6pt}
th{background:#e8eef7;text-align:left;padding:3px 5px;border-bottom:1.5px solid #2a5db0;font-weight:bold}
td{padding:2.5px 5px;border-bottom:0.5px solid #ddd;vertical-align:top}
p{margin:4px 0}ul{margin:4px 0 4px 18px;padding:0}li{margin:2px 0}
.chapter{page-break-before:always}
a{color:#2a5db0}
</style>"""
def mdhtml(s): return markdown.markdown(s,extensions=['tables'])
html="<html><head><meta charset='utf-8'>"+CSS+"</head><body>"+mdhtml("\n".join(idx))+"".join("<div class=chapter>"+mdhtml(c)+"</div>" for c in chapters)+"</body></html>"
open(f"{OUT}/Week{WEEK}_{SEASON}_all_games.html",'w').write(html)
print("ok",len(chapters))
