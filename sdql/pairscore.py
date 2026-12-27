# Second/third-order scoring: pairs and triples of traits on spot anchors, counted only where the two history halves agree.
import sys,os,math,itertools,warnings,hashlib; warnings.filterwarnings('ignore')
SP=os.path.dirname(os.path.abspath(__file__)); os.chdir(SP)
MODE=sys.argv[1] if len(sys.argv)>1 else 'week'; W=int(sys.argv[2]) if len(sys.argv)>2 else 16
HIST=os.environ.get('HIST','window'); AGREE=os.environ.get('AGREE','halves'); MONO=os.environ.get('MONO','0')=='1'; TAG=os.environ.get('TAG','')
src=open('gen.py').read(); pre=src[:src.index('# ---------------- per game')]; sys.argv=['gen.py',str(W)]; exec(pre)
import numpy as np, pandas as pd
D=d[(d.season<=2025)&(d.cover.notna())].reset_index(drop=True)
TR=[t for t in T if t not in ('outdoors','dome')]
TM={t:tt(D,t).values for t in TR}
season=D.season.values; week=D.week.values; cover=D.cover.values; home=D.home.values.astype(bool); neutral=D.neutral.values.astype(bool)
fav=D.fav.values.astype(bool); dog=D.dog.values.astype(bool); line=D.line.values; dvv=D.dv.values.astype(bool); slot=D.slot.values
la=np.abs(line); B1=la<=3; B2=(la>=3.5)&(la<=6.5); B3=(la>=7)&(la<=9.5); B4=la>=10
def bm(l):
    a=abs(l); return (B1 if a<=3 else B2 if a<=6.5 else B3 if a<=9.5 else B4)&(np.sign(line)==np.sign(l))
PRIME=('Thursday night','Sunday night','Monday night')
def side_score(s,hmask,split):
    """s: team-game row. hmask: history rows allowed. split: last season of first half."""
    base=(fav if s.fav else dog)&hmask
    if s.neutral: A=[base,base&bm(s.line)]+([base&dvv] if s.dv else [])
    else:
        sitem=base&(home==bool(s.home))&~neutral; A=[sitem,sitem&bm(s.line)]
        if s.dv: A+=[sitem&dvv,sitem&dvv&bm(s.line)]
        if s.slot in PRIME: A+=[sitem&(slot==s.slot),base&(slot==s.slot)&bm(s.line)]
    row=pd.DataFrame([s]); trs=[]
    for t in TR:
        if s.neutral and t in TRAVEL: continue
        try:
            if bool(tt(row,t).iloc[0]): trs.append(t)
        except Exception: pass
    hs=sorted(set(season[hmask]))
    if AGREE=='thirds' and len(hs)>=6:
        k=len(hs)//3; PARTS=[np.isin(season,hs[:k]),np.isin(season,hs[k:2*k]),np.isin(season,hs[2*k:])]
    else: PARTS=[season<=split,season>split]
    seen=set(); score=0.0; fo=0; ag=0; rows=[]
    def ev(mm,apc,label,nmin):
        nonlocal score,fo,ag
        c=cover[mm]; w=(c==1).sum(); l=(c==-1).sum(); n=w+l
        if n<nmin: return None
        key=hashlib.md5(np.packbits(mm).tobytes()).hexdigest()
        if key in seen: return None
        seen.add(key)
        pc=w/n; ps=[]
        for pm in PARTS:
            cc=cover[mm&pm]; ww=(cc==1).sum(); ll=(cc==-1).sum()
            if ww+ll<4: return None
            ps.append(ww/(ww+ll))
        if any((p-.5)*(pc-.5)<=0 for p in ps): return None   # every part on the same side of 50 as the whole
        p1,p2=ps[0],ps[-1]
        ex=pc-apc; score+=ex*math.sqrt(n); fo+=ex>=.08; ag+=ex<=-.08
        rows.append((abs(ex)*math.sqrt(n),label,w,l,pc,n,p1,p2,ex,apc,ai)); return (abs(ex)*math.sqrt(n),mm,label)
    for ai,m in enumerate(A):
        c=cover[m]; aw=(c==1).sum(); al=(c==-1).sum()
        if aw+al<10: continue
        apc=aw/(aw+al); pairs=[]
        single={}
        if MONO:
            for t in trs:
                c_=cover[m&TM[t]]; w_=(c_==1).sum(); l_=(c_==-1).sum(); single[t]=(w_/(w_+l_)-apc) if w_+l_>=10 else 0.0
        for t1,t2 in itertools.combinations(trs,2):
            if MONO:
                c_=cover[m&TM[t1]&TM[t2]]; w_=(c_==1).sum(); l_=(c_==-1).sum()
                if w_+l_<20: continue
                exp=w_/(w_+l_)-apc
                if not (single[t1]*exp>0 and single[t2]*exp>0): continue
            r=ev(m&TM[t1]&TM[t2],apc,f"{t1} + {t2}",20)
            if r: pairs.append((r[0],r[1],t1,t2))
        pairs.sort(key=lambda z:-z[0])
        for sc,mm,t1,t2 in pairs[:12]:
            for t3 in trs:
                if t3 in (t1,t2): continue
                ev(mm&TM[t3],apc,f"{t1} + {t2} + {t3}",15)
    rows.sort(key=lambda z:-z[0]); return score,fo,ag,rows
if MODE in ('test','loso'):
    out=[]; cuts=[]
    for Y in range(int(os.environ.get('START','2021')),int(os.environ.get('END','2026'))):
        hist=(season<Y) if MODE=='test' else ((season!=Y)&(season<=2025)); seasons=sorted(set(season[hist])); split=seasons[len(seasons)//2-1]
        G=D[(D.season==Y)&(D.week>=4)&(D.cover!=0)]
        for gid,gg in G.groupby('game_id'):
            if len(gg)!=2: continue
            res={}
            for _,s in gg.iterrows():
                wlo=max(1,s.week-3); hm=hist&(week>=wlo)&(week<=s.week) if HIST=='window' else hist&(week>=2)
                sc,fo,ag,rws=side_score(s,hm,split); res[s.team]=(sc,fo,ag,s.cover)
                for r in rws: cuts.append((Y,int(s.week),gid,s.team,r[1],int(r[2]),int(r[3]),r[5],r[6],r[7],r[8],r[9],r[10],int(s.cover),bool(s.home),bool(s.fav)))
            out.append((Y,gid,res))
        print(Y,len(G)//2,flush=True)
    import pickle; pickle.dump(out,open(f'pairscore_test{TAG}.pkl','wb')); pickle.dump(cuts,open(f'pairscore_cuts{TAG}.pkl','wb')); print('cuts',len(cuts))
    # evaluate
    sides=[(Y,t,v[0],v[1],v[2],v[3]) for Y,g,r in out for t,v in r.items()]
    S=pd.DataFrame(sides,columns=['season','team','score','fo','ag','cover'])
    print("\nSide score thresholds (both sides of every game scored):")
    for thr in [0,2,4,6,8,10]:
        x=S[S.score>=thr]; w=(x.cover==1).sum(); l=(x.cover==-1).sum(); print(f"  score ≥ {thr:>2}: {w}-{l} ({100*w/max(1,w+l):.1f}%, n={w+l})")
    print("Net breadth (for − against):")
    for thr in [1,2,3,4,6]:
        x=S[(S.fo-S.ag)>=thr]; w=(x.cover==1).sum(); l=(x.cover==-1).sum(); print(f"  net ≥ {thr}: {w}-{l} ({100*w/max(1,w+l):.1f}%, n={w+l})")
    print("Game pick = higher-scoring side, by margin:")
    rows=[]
    for Y,g,r in out:
        items=sorted(r.items(),key=lambda kv:-kv[1][0]); hi,lo=items
        rows.append((Y,hi[0],hi[1][0]-lo[1][0],hi[1][3]))
    Gm=pd.DataFrame(rows,columns=['season','team','margin','cover'])
    for thr in [0,2,4,6,8,12]:
        x=Gm[Gm.margin>=thr]; w=(x.cover==1).sum(); l=(x.cover==-1).sum(); print(f"  margin ≥ {thr:>2}: {w}-{l} ({100*w/max(1,w+l):.1f}%, n={w+l})")
    print("By season, margin ≥ 4:")
    for Y,x in Gm[Gm.margin>=4].groupby('season'): w=(x.cover==1).sum(); l=(x.cover==-1).sum(); print(f"  {Y}: {w}-{l}")
else:
    hm=((season<=2025)&(week>=max(1,W-3))&(week<=W)) if HIST=='window' else ((season<=2025)&(week>=2)); split=2020; res=[]
    for _,s in cur[cur.line.notna()].iterrows():
        sc,fo,ag,rows=side_score(s,hm,split); res.append((sc,fo,ag,s,rows))
    res.sort(key=lambda z:-z[0])
    print(f"| Side | Spot | Day | Pair score | For / Against | Top cut |\n|---|---|---|---|---|---|")
    for sc,fo,ag,s,rows in res:
        site='neutral' if s.neutral else 'home' if s.home else 'road'; top=f"{rows[0][1]} {rows[0][2]}–{rows[0][3]} ({100*rows[0][4]:.0f}%, n={rows[0][5]})" if rows else '—'
        print(f"| {s.team} {sline(s.line)} | {site} vs {s.opp} | {s.weekday} | {sc:+.1f} | {fo} / {ag} | {top} |")
    import pickle; pickle.dump(res,open(f'week{W}/pairscore{W}.pkl','wb'))
