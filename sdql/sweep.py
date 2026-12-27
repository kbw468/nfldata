import sys, os, math, re, itertools
SP=os.path.dirname(os.path.abspath(__file__)); os.chdir(SP)
WEEK=int(sys.argv[1]) if len(sys.argv)>1 else 9
src=open('gen.py').read(); pre=src[:src.index('# ---------------- per game')]
sys.argv=['gen.py',str(WEEK)]; exec(pre)
exec(src[src.index('# ---------------- HTML'):src.index('html="<html>')])
import pandas as pd, numpy as np
FAMILIES={
 'Site, line and venue':['home favorite','road favorite','neutral site','fav −1 to −3','fav −3.5 to −6.5','fav −7 to −9.5','fav −10 or more','division game','dome','outdoors'],
 'Slot':['Thursday night','Sunday early window','Sunday late window','Sunday night','Monday night'],
 'Last result':['off a win','off a loss','off a 1-score win','off a 1-score loss','off a win by 14+','off a win by 20+','off a loss by 14+','off an upset win as dog','off a loss as favorite','off a cover','off an ATS miss','off a home game','off a road game','off a prime-time game','off a division game','2nd straight home game','2nd straight road game'],
 'Prior-week line':['off a loss as home favorite','off a win as home favorite','off a loss as road favorite','off a win as road favorite','off a loss as a dog','off a win as road dog','off a loss as fav vs division opp','off a win as fav vs division opp','favored by 3+ last week','favored by 7+ last week','dog of 3+ last week','dog of 7+ last week','favorite last week, dog now','dog last week, favorite now','line moved toward team 3+ vs last week','line moved against team 3+ vs last week'],
 'Last box score':['scored ≤21 last','scored ≥30 last','scored 27–33 last','allowed ≤21 last','allowed ≥27 last','allowed ≥30 last','off yards ≤300 last','off yards ≥400 last','TO ≤1 last','TO ≥3 last'],
 'Last EPA / success':['off EPA ≤0 last','off EPA ≥ +8 last','def EPA allowed ≤ −5 last','def EPA allowed ≥ +10 last','net EPA ≥ +10 last','net EPA ≤ −10 last','success rate ≤ .40 last','success rate ≥ .50 last','won last despite off EPA ≤ −1'],
 'Rest':['equal rest','rest edge ≥3 days','rest deficit ≥3 days','rest edge ≥6 days','rest deficit ≥6 days','long rest (≥10 days)','short week','off a bye','opponent off a bye','both off a bye','off a bye, opponent not','opponent off a bye, team not','off a bye after a loss','off a bye after a win','opponent off a bye after a loss','opponent off a bye after a win'],
 'Travel':['short trip <200 mi','trip 200–1000 mi','trip ≥1000 mi','0 time zones','2+ time zones','host of a short-trip visitor (<200 mi)','host of a visitor off 2+ time zones'],
 'Opponent last':['opponent off a win','opponent off a loss','opponent off a cover','opponent off an ATS miss','opponent off a win by 20+','opponent off a loss by 14+','opponent allowed ≥27 last','opponent scored ≤13 last','opponent TO ≥3 last','opponent off an upset win as dog','both off a win','both off a loss'],
 'Lookahead':['next game is home','next game is road','next game is home non-division','next game is road non-division','next game is division','next game is prime time','bye next week','opponent has bye next week','both have bye next week','bye next week, opponent not','opponent bye next week, team not'],
 'Season state':['undefeated entering','winless entering'],
}
EXTRA={'home favorite':lambda x:x.home&~x.neutral,'road favorite':lambda x:(~x.home)&~x.neutral,'neutral site':lambda x:x.neutral,
 'fav −1 to −3':lambda x:x.line.abs()<=3,'fav −3.5 to −6.5':lambda x:(x.line.abs()>=3.5)&(x.line.abs()<=6.5),'fav −7 to −9.5':lambda x:(x.line.abs()>=7)&(x.line.abs()<=9.5),'fav −10 or more':lambda x:x.line.abs()>=10,
 'division game':lambda x:x.dv,'Thursday night':lambda x:x.slot=='Thursday night','Sunday early window':lambda x:x.slot=='Sunday early window','Sunday late window':lambda x:x.slot=='Sunday late window','Sunday night':lambda x:x.slot=='Sunday night','Monday night':lambda x:x.slot=='Monday night'}
def mask(x,k): return pd.Series(EXTRA[k](x) if k in EXTRA else T[k](x),index=x.index).fillna(False).astype(bool)
def z(p,n): return (p-.5)/math.sqrt(.25/n) if n else float('nan')
def pctf(p): return f"{100*p:.1f}%"
def seasons_agree(x,direction,col='cover'):
    out=[]
    for y,gq in x.groupby('season'):
        w=(gq[col]==1).sum(); l=(gq[col]==-1).sum()
        if w+l==0: continue
        out.append((w/(w+l)-.5)*direction>0)
    return sum(out),len(out)
def ats_row(x,label):
    w,l,p,pc,n=rec(x)
    if n<20: return None
    a=x[x.season<=2020]; b=x[x.season>=2021]; wa,la,_,pa,na=rec(a); wb,lb,_,pb,nb=rec(b); direction=1 if pc>=.5 else -1; sa,st_=seasons_agree(x,direction)
    survive=(n>=40 and abs(pc-.5)>=.04 and (pa-.5)*direction>=.02 and (pb-.5)*direction>=.02 and sa>=math.ceil(st_*0.6))
    return dict(label=label,ats=wlp(w,l,p),pct=pc,n=n,z=z(pc,n),h1=f"{wlp(wa,la,0)} {pctf(pa)}" if na else '—',h2=f"{wlp(wb,lb,0)} {pctf(pb)}" if nb else '—',seasons=f"{sa}/{st_}",survive=survive,direction=direction)
def ou_row(x,label):
    o,u,pc,n=ourec(x)
    if n<20: return None
    a=x[x.season<=2020]; b=x[x.season>=2021]; oa,ua,pa,na=ourec(a); ob,ub,pb,nb=ourec(b); direction=1 if pc>=.5 else -1; sa,st_=seasons_agree(x,direction,'ou')
    survive=(n>=40 and abs(pc-.5)>=.04 and (pa-.5)*direction>=.02 and (pb-.5)*direction>=.02 and sa>=math.ceil(st_*0.6))
    return dict(label=label,ats=f"{o}–{u}",pct=pc,n=n,z=z(pc,n),h1=f"{oa}–{ua} {pctf(pa)}" if na else '—',h2=f"{ob}–{ub} {pctf(pb)}" if nb else '—',seasons=f"{sa}/{st_}",survive=survive,direction=direction)
def table(rows,kind='ATS'):
    return md_table(['Cut',kind,'Pct','z','2015–20','2021–25','Seasons agree','Verdict'],[[r['label'],r['ats'],pctf(r['pct']),f"{r['z']:+.2f}".replace('-','−'),r['h1'],r['h2'],r['seasons'],('**survives**' if r['survive'] else 'noise')] for r in rows])
md=[]; P=md.append
P(f"# Week {WEEK} {SEASON} — Favorite-only sweep and Over sweep\n")
P(f"Window: weeks {WIN}, 2015–2025 (rolling, three weeks either side of week {WEEK}), league-wide, regular season. Favorites = line < 0 at any site. Strength: z = (pct − 50%) ÷ √(0.25 ÷ n). Breadth: the two hold-out halves (2015–20, 2021–25) and the count of seasons on the same side of 50%. A cut **survives** when n ≥ 40, full-window pct is at least 4 points off 50%, both halves lean the same way by 2+ points, and at least 60% of seasons agree.\n")
F=H[H.fav].copy(); w,l,p,pc,n=rec(F)
P(f"## 1. Favorites, all cuts\n\nBase population: all favorites, weeks {WIN}, 2015–25: ATS {wlp(w,l,p)} ({pctf(pc)}, n={n}), z {z(pc,n):+.2f}.\n")
surv_fav=[]
for fam,keys in FAMILIES.items():
    rows=[]
    for k in keys:
        if k not in T and k not in EXTRA: continue
        r=ats_row(F[mask(F,k)],k)
        if r: rows.append(r)
    if not rows: continue
    rows.sort(key=lambda r:-abs(r['z'])); P(f"### {fam}\n"); P(table(rows)+"\n"); surv_fav+=[r for r in rows if r['survive']]
P("## 2. Favorite cuts that survive\n"); surv_fav.sort(key=lambda r:-abs(r['z']))
if surv_fav:
    rows=[]
    for r in surv_fav:
        k=r['label']; x=F[mask(F,k)]; hm=x[x.home&~x.neutral]; rd=x[(~x.home)&~x.neutral]
        def s_(y):
            w,l,p,pc,n=rec(y); return f"{wlp(w,l,p)} {pctf(pc)}" if n>=15 else '—'
        rows.append([k,r['ats'],pctf(r['pct']),f"{r['z']:+.2f}".replace('-','−'),'for the favorite' if r['direction']>0 else 'against the favorite',s_(hm),s_(rd)])
    P(md_table(['Cut','ATS','Pct','z','Leans','Home favs','Road favs'],rows)+"\n")
else: P("None.\n")
P(f"## 3. Week {WEEK} favorites scored on the survivors\n")
favs=cur[cur.fav&cur.line.notna()].copy(); rows=[]; detail=[]
for _,s in favs.sort_values('line').iterrows():
    row=pd.DataFrame([s]); plus=[]; minus=[]; score=0
    for r in surv_fav:
        k=r['label']
        try: tr_=bool(mask(row,k).iloc[0])
        except Exception: tr_=False
        if tr_: score+=r['z']; (plus if r['direction']>0 else minus).append(f"{k} ({r['z']:+.1f})")
    rows.append([f"{s.team} {sline(s.line)}",f"{'home' if s.home and not s.neutral else 'neutral' if s.neutral else 'road'} vs {s.opp}",f"{score:+.2f}",len(plus),len(minus)]); detail.append((f"{s.team} {sline(s.line)}",score,plus,minus))
rows.sort(key=lambda r:-float(r[2])); P(md_table(['Favorite','Spot','Score','Cuts for','Cuts against'],rows)+"\n")
for name,score,plus,minus in sorted(detail,key=lambda t:-t[1]): P(f"- <span class=team>{name}</span> ({score:+.2f}): for — {', '.join(plus) if plus else 'none'}. Against — {', '.join(minus) if minus else 'none'}.")
P("")
HG=H[H.home].copy()
GF={
 'Slot':{'Thursday night':lambda x:x.slot=='Thursday night','Sunday early window':lambda x:x.slot=='Sunday early window','Sunday late window':lambda x:x.slot=='Sunday late window','Sunday night':lambda x:x.slot=='Sunday night','Monday night':lambda x:x.slot=='Monday night'},
 'Venue and line':{'dome':lambda x:x.dome,'outdoors':lambda x:~x.dome,'division game':lambda x:x.dv,'non-division':lambda x:~x.dv,'line within 3':lambda x:x.line.abs()<=3,'favorite by 3.5 to 6.5':lambda x:(x.line.abs()>=3.5)&(x.line.abs()<=6.5),'favorite by 7+':lambda x:x.line.abs()>=7,'home dog':lambda x:x.dog,'home favorite':lambda x:x.fav,'neutral site':lambda x:x.neutral},
 'Total band':{'total ≤39':lambda x:x.total_line<=39,'total 39.5–43':lambda x:(x.total_line>39)&(x.total_line<=43),'total 43.5–46':lambda x:(x.total_line>43)&(x.total_line<=46),'total 46.5–49':lambda x:(x.total_line>46)&(x.total_line<=49),'total 49.5–52':lambda x:(x.total_line>49)&(x.total_line<=52),'total ≥52.5':lambda x:x.total_line>=52.5},
 'Last week totals':{'both teams went over last week':lambda x:(x.last_ou==1)&(x.opp_last_ou==1),'both teams went under last week':lambda x:(x.last_ou==-1)&(x.opp_last_ou==-1),'home went over last week':lambda x:x.last_ou==1,'visitor went over last week':lambda x:x.opp_last_ou==1,'split (one over, one under)':lambda x:((x.last_ou==1)&(x.opp_last_ou==-1))|((x.last_ou==-1)&(x.opp_last_ou==1))},
 'Last week scoring':{'both scored 27+ last week':lambda x:(x.last_score>=27)&(x.opp_last_score>=27),'both scored ≤17 last week':lambda x:(x.last_score<=17)&(x.opp_last_score<=17),'both allowed 27+ last week':lambda x:(x.last_opp_score>=27)&(x.opp_last_opp_score>=27),'both allowed ≤17 last week':lambda x:(x.last_opp_score<=17)&(x.opp_last_opp_score<=17)},
 'Last week EPA / turnovers':{'home off EPA ≥ +8 last':lambda x:x.last_off_epa_pbp>=8,'visitor off EPA ≥ +8 last':lambda x:x.opp_last_off_epa_pbp>=8,'both off EPA ≥ +5 last':lambda x:(x.last_off_epa_pbp>=5)&(x.opp_last_off_epa_pbp>=5),'both off EPA ≤ 0 last':lambda x:(x.last_off_epa_pbp<=0)&(x.opp_last_off_epa_pbp<=0),'home TO ≥3 last':lambda x:x.last_to>=3,'visitor TO ≥3 last':lambda x:x.opp_last_to>=3,'both TO ≤1 last':lambda x:(x.last_to<=1)&(x.opp_last_to<=1)},
 'Rest and travel':{'equal rest':lambda x:x.rest_edge==0,'rest gap ≥3 days':lambda x:x.rest_edge.abs()>=3,'a team off a bye':lambda x:(x.rest>=13)|(x.opp_rest>=13),'home off a bye':lambda x:x.rest>=13,'visitor off a bye':lambda x:x.opp_rest>=13,'both off a bye':lambda x:(x.rest>=13)&(x.opp_rest>=13),'a team has bye next week':lambda x:(x.next_rest>=13)|(x.opp_next_rest>=13),'both have bye next week':lambda x:(x.next_rest>=13)&(x.opp_next_rest>=13),'short week for a team':lambda x:(x.rest<=5)|(x.opp_rest<=5),'visitor <200 mi':lambda x:x.opp_miles<200,'visitor 200–1000 mi':lambda x:(x.opp_miles>=200)&(x.opp_miles<=1000),'visitor ≥1000 mi':lambda x:x.opp_miles>=1000,'visitor off 2+ time zones':lambda x:x.tz>=2},
 'Form':{'both off a win':lambda x:(x.last_win==1)&(x.opp_last_win==1),'both off a loss':lambda x:(x.last_win==-1)&(x.opp_last_win==-1),'both off a cover':lambda x:(x.last_cover==1)&(x.opp_last_cover==1),'both off an ATS miss':lambda x:(x.last_cover==-1)&(x.opp_last_cover==-1),'home off a prime-time game':lambda x:x.last_prime==True},
}
gm_=lambda f,x: pd.Series(f(x),index=x.index).fillna(False).astype(bool)
o,u,pc,n=ourec(HG); P(f"## 4. Over sweep, all cuts\n\nBase population: all games, weeks {WIN}, 2015–25: O–U {o}–{u} ({pctf(pc)} over, n={n}), z {z(pc,n):+.2f}.\n")
surv_over=[]
for fam,ks in GF.items():
    rows=[]
    for k,f in ks.items():
        r=ou_row(HG[gm_(f,HG)],k)
        if r: rows.append(r)
    rows.sort(key=lambda r:-abs(r['z'])); P(f"### {fam}\n"); P(table(rows,'Over–Under')+"\n"); surv_over+=[(r['label'],ks[r['label']],r) for r in rows if r['survive']]
P("## 5. Cuts that lean over and survive\n")
overs=[(k,f,r) for k,f,r in surv_over if r['direction']>0]; unders=[(k,f,r) for k,f,r in surv_over if r['direction']<0]; overs.sort(key=lambda t:-t[2]['z'])
P(md_table(['Cut','O–U','Over pct','z','2015–20','2021–25','Seasons agree'],[[k,r['ats'],pctf(r['pct']),f"{r['z']:+.2f}",r['h1'],r['h2'],r['seasons']] for k,f,r in overs])+"\n" if overs else "No single cut leans over and survives.\n")
P(f"Surviving under cuts: {', '.join(k for k,f,r in sorted(unders,key=lambda t:t[2]['z'])) if unders else 'none'}.\n")
P("### Two-way over cuts\n\nPairs of the cuts above, same tests, n ≥ 40, leaning over.\n")
pairs=[]; flat=[(k,f) for fam,ks in GF.items() for k,f in ks.items()]
for (k1,f1),(k2,f2) in itertools.combinations(flat,2):
    x=HG[gm_(f1,HG)&gm_(f2,HG)]; r=ou_row(x,f"{k1}, {k2}")
    if r and r['survive'] and r['direction']>0 and r['n']>=40: pairs.append((k1,k2,f1,f2,r))
pairs.sort(key=lambda t:-t[4]['z'])
P(md_table(['Cut','O–U','Over pct','z','2015–20','2021–25','Seasons agree'],[[r['label'],r['ats'],pctf(r['pct']),f"{r['z']:+.2f}",r['h1'],r['h2'],r['seasons']] for *_,r in pairs[:25]])+"\n" if pairs else "None.\n")
P(f"## 6. Week {WEEK} games scored for the over\n"); rows=[]; det=[]
for _,s in cur[cur.home&cur.total_line.notna()].iterrows():
    row=pd.DataFrame([s]); score=0; plus=[]; minus=[]
    for k,f,r in surv_over:
        try: tr_=bool(gm_(f,row).iloc[0])
        except Exception: tr_=False
        if tr_: score+=r['z']; (plus if r['direction']>0 else minus).append(f"{k} ({r['z']:+.1f})")
    for k1,k2,f1,f2,r in pairs:
        try: tr_=bool((gm_(f1,row)&gm_(f2,row)).iloc[0])
        except Exception: tr_=False
        if tr_: score+=r['z']; plus.append(f"{k1} + {k2} ({r['z']:+.1f})")
    rows.append([f"{s.opp} at {s.team}",s.total_line,f"{score:+.2f}",len(plus),len(minus)]); det.append((f"{s.opp} at {s.team} {s.total_line}",score,plus,minus))
rows.sort(key=lambda r:-float(r[2])); P(md_table(['Game','Total','Over score','Over cuts','Under cuts'],rows)+"\n")
for name,score,plus,minus in sorted(det,key=lambda t:-t[1]): P(f"- <span class=team>{name}</span> ({score:+.2f}): over — {', '.join(plus) if plus else 'none'}. Under — {', '.join(minus) if minus else 'none'}.")
txt="\n".join(md).replace('(-','(−')
open(f"{OUT}/Week{WEEK}_{SEASON}_sweeps.md",'w').write(txt)
open(f"{OUT}/Week{WEEK}_{SEASON}_sweeps.html",'w').write("<html><head><meta charset='utf-8'>"+CSS+"</head><body>"+mdhtml(txt)+"</body></html>"); print('sweeps ok',len(surv_fav),len(overs),len(pairs))
