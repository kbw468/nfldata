import pickle, pandas as pd, numpy as np, itertools
C=pd.DataFrame(pickle.load(open('pairscore_cuts.pkl','rb')),columns=['season','week','gid','team','label','w','l','n','p1','p2','ex','apc','anchor','cover','home','fav'])
C['sc']=C.ex*np.sqrt(C.n); C['order']=C.label.str.count(' \\+ ')+1; C['hs']=np.minimum((C.p1-.5).abs(),(C.p2-.5).abs())
C['spot']=np.where(C.home,'home','road')+' '+np.where(C.fav,'fav','dog')
def sides(sub):
    S=sub.groupby(['season','week','gid','team']).agg(score=('sc','sum'),mean_ex=('ex','mean'),ncuts=('ex','size'),fo=('ex',lambda v:(v>=.08).sum()),ag=('ex',lambda v:(v<=-.08).sum()),maxsc=('sc','max'),cover=('cover','first'),spot=('spot','first'),home=('home','first'),fav=('fav','first')).reset_index()
    # opponent score for margin
    opp=S[['season','gid','team','score']].rename(columns={'team':'opp_team','score':'opp_score'})
    S=S.merge(opp,on=['season','gid']); S=S[S.team!=S.opp_team]; S['margin']=S.score-S.opp_score; S['net']=S.fo-S.ag; S['ratio']=S.fo/(S.fo+S.ag+1)
    return S
def rec(x): w=int((x.cover==1).sum()); l=int((x.cover==-1).sum()); return w,l,(w/(w+l) if w+l else np.nan)
results=[]
def test(name,S,mask):
    a=S[mask&(S.season<=2023)]; b=S[mask&(S.season>=2024)]; t=S[mask]
    wa,la,pa=rec(a); wb,lb,pb=rec(b); w,l,p=rec(t)
    if w+l<60: return
    results.append(dict(rule=name,n=w+l,pct=p,z=(w-l)/np.sqrt(w+l),p21_23=pa,n21=wa+la,p24_25=pb,n24=wb+lb,both=(pa>.5)==(pb>.5)))
variants={'all cuts':C,'pairs only':C[C.order==2],'triples only':C[C.order==3],'n≥30':C[C.n>=30],'|ex|≥.10':C[C.ex.abs()>=.10],'halves each ≥5':C[C.hs>=.05],'anchor site×role':C[C.anchor==0],'anchor bucket':C[C.anchor==1]}
for vname,sub in variants.items():
    S=sides(sub)
    for thr in [5,10,15,20,30,40,50,60,80,100,150]:
        test(f"{vname} | score ≥ {thr}",S,S.score>=thr); test(f"{vname} | score ≤ −{thr} (fade)",S,S.score<=-thr)
    for thr in [.02,.04,.06,.08,.10]:
        test(f"{vname} | mean excess ≥ {thr}",S,S.mean_ex>=thr); test(f"{vname} | mean excess ≤ −{thr} (fade)",S,S.mean_ex<=-thr)
    for thr in [10,20,40,60,80,100,150]: test(f"{vname} | margin ≥ {thr}",S,S.margin>=thr)
    for thr in [3,5,8,12,20]: test(f"{vname} | net breadth ≥ {thr}",S,S.net>=thr); test(f"{vname} | net breadth ≤ −{thr} (fade)",S,S.net<=-thr)
    for r in [.7,.8,.9]: test(f"{vname} | for-ratio ≥ {r}, ≥10 cuts",S,(S.ratio>=r)&(S.ncuts>=10))
    for k in [1,2,3,5]:
        S['rk']=S.groupby(['season','week']).score.rank(ascending=False,method='first'); test(f"{vname} | top {k} per week by score",S,S.rk<=k)
        S['rkm']=S.groupby(['season','week']).margin.rank(ascending=False,method='first'); test(f"{vname} | top {k} per week by margin",S,S.rkm<=k)
    for sp in ['home fav','road fav','home dog','road dog']:
        for thr in [10,20,40,60]:
            test(f"{vname} | {sp}, score ≥ {thr}",S,(S.spot==sp)&(S.score>=thr)); test(f"{vname} | {sp}, score ≤ −{thr} (fade)",S,(S.spot==sp)&(S.score<=-thr))
        for thr in [20,40,80]: test(f"{vname} | {sp}, margin ≥ {thr}",S,(S.spot==sp)&(S.margin>=thr))
R=pd.DataFrame(results); print("configurations tested:",len(R))
R['fade']=R.rule.str.contains('fade'); 
pd.set_option('display.width',220); pd.set_option('display.max_colwidth',60)
def show(df,title,k=15):
    print(f"\n=== {title} ===")
    d_=df.copy(); d_['pct']=(100*d_.pct).round(1); d_['p21_23']=(100*d_.p21_23).round(1); d_['p24_25']=(100*d_.p24_25).round(1); d_['z']=d_.z.round(2)
    print(d_[['rule','n','pct','z','p21_23','n21','p24_25','n24','both']].head(k).to_string(index=False))
# for fade rules, "success" is the side NOT covering; convert so pct = pct of rule being right
R2=R.copy(); f=R2.fade; R2.loc[f,'pct']=1-R2.loc[f,'pct']; R2.loc[f,'p21_23']=1-R2.loc[f,'p21_23']; R2.loc[f,'p24_25']=1-R2.loc[f,'p24_25']; R2.loc[f,'z']=-R2.loc[f,'z']
show(R2.sort_values('z',ascending=False),"Best cells by z (rule-right pct), ALL configs")
show(R2[R2.both&(R2.p21_23>.5)&(R2.p24_25>.5)].sort_values('z',ascending=False),"Best cells that are right in BOTH periods")
show(R2[(R2.n>=300)].sort_values('z',ascending=False),"Best cells with n ≥ 300")
show(R2.sort_values('z'),"Worst cells (rule most wrong)",8)
# null: expected max z over this many correlated configs — approximate by permutation of cover within season-week
print("\n=== Null check: shuffle covers within (season, week) 200 times, record max z over the same grid ===")
rng=np.random.default_rng(1); base=sides(C); mx=[]
grid=[('score',t) for t in [10,20,40,60,100]]+[('margin',t) for t in [20,40,80]]+[('net',t) for t in [5,8,12]]
for it in range(200):
    S=base.copy(); S['cover']=S.groupby(['season','week']).cover.transform(lambda v: rng.permutation(v.values)); zs=[]
    for col,t in grid:
        for sign in [1,-1]:
            x=S[sign*S[col]>=t]; w=(x.cover==1).sum(); l=(x.cover==-1).sum()
            if w+l>=60: zs.append(abs(w-l)/np.sqrt(w+l))
        for sp in ['home fav','road fav','home dog','road dog']:
            x=S[(S.spot==sp)&(S[col]>=t)]; w=(x.cover==1).sum(); l=(x.cover==-1).sum()
            if w+l>=60: zs.append(abs(w-l)/np.sqrt(w+l))
    mx.append(max(zs))
print(f"max |z| under null over a 56-cell sub-grid: median {np.median(mx):.2f}, 90th pct {np.percentile(mx,90):.2f}, 99th {np.percentile(mx,99):.2f}")
R2.to_csv('gridsearch.csv',index=False)
