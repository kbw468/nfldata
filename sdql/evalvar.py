import pickle, pandas as pd, numpy as np, sys
def load(tag):
    C=pd.DataFrame(pickle.load(open(f'pairscore_cuts{tag}.pkl','rb')),columns=['season','week','gid','team','label','w','l','n','p1','p2','ex','apc','anchor','cover','home','fav'])
    C['sc']=C.ex*np.sqrt(C.n); return C
def sides(C):
    S=C.groupby(['season','week','gid','team']).agg(score=('sc','sum'),mean_ex=('ex','mean'),ncuts=('ex','size'),fo=('ex',lambda v:(v>=.08).sum()),ag=('ex',lambda v:(v<=-.08).sum()),cover=('cover','first')).reset_index()
    opp=S[['season','gid','team','score']].rename(columns={'team':'opp_team','score':'opp_score'}); S=S.merge(opp,on=['season','gid']); S=S[S.team!=S.opp_team]; S['margin']=S.score-S.opp_score; S['net']=S.fo-S.ag; return S
def rec(x): w=int((x.cover==1).sum()); l=int((x.cover==-1).sum()); return w,l,w+l,(100*w/(w+l) if w+l else float('nan'))
def line(name,S,mask):
    a=rec(S[mask&(S.season<=2023)]); b=rec(S[mask&(S.season>=2024)]); t=rec(S[mask])
    return f"| {name} | {t[0]}–{t[1]} | {t[3]:.1f}% | {a[0]}–{a[1]} {a[3]:.0f}% | {b[0]}–{b[1]} {b[3]:.0f}% |"
for tag,label in [('','baseline: trailing 4 weeks, halves'),('_all','all weeks history'),('_thirds','thirds must agree'),('_mono','monotone pairs only')]:
    C=load(tag); S=sides(C); q=S.score.quantile([.5,.75,.9]).round(1).tolist()
    print(f"\n### {label} — cuts {len(C):,}, side-score quantiles 50/75/90 = {q}\n| Rule | All | Pct | 2021–23 | 2024–25 |\n|---|---|---|---|---|")
    for thr in [q[1],q[2]]:
        print(line(f"score ≥ {thr} (top {'25' if thr==q[1] else '10'}%)",S,S.score>=thr))
    print(line("score ≤ 25th pct (fade)",S,S.score<=S.score.quantile(.25)))
    for thr in [S.margin.quantile(.75),S.margin.quantile(.9)]: print(line(f"margin ≥ {thr:.1f}",S,S.margin>=thr))
    print(line("net breadth ≥ 75th pct",S,S.net>=S.net.quantile(.75)))
    print(line("mean excess ≥ .06",S,S.mean_ex>=.06))
    S['rk']=S.groupby(['season','week']).score.rank(ascending=False,method='first'); print(line("top 3 per week by score",S,S.rk<=3))
    S['rkm']=S.groupby(['season','week']).margin.rank(ascending=False,method='first'); print(line("top 3 per week by margin",S,S.rkm<=3))
