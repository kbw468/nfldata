import pickle, pandas as pd, numpy as np
C=pd.DataFrame(pickle.load(open('pairscore_cuts.pkl','rb')),columns=['season','week','gid','team','label','w','l','n','p1','p2','ex','apc','anchor','cover','home','fav'])
C['dir']=np.sign(C.ex); C['hit']=(C.dir==C.cover).astype(int); C['traits']=C.label.str.split(' \\+ '); C['sc']=C.ex*np.sqrt(C.n)
C['spot']=np.where(C.home,'home','road')+' '+np.where(C.fav,'fav','dog')
exec(open('sweep.py').read().split('FAMILIES=')[1].split('\nEXTRA=')[0].join(['FAMILIES=','']))
FAM={k:f for f,ks in FAMILIES.items() for k in ks}
def side_eval(sub,seasons,label,thr=(20,40,60)):
    S=sub[sub.season.isin(seasons)].groupby(['season','gid','team']).agg(score=('sc','sum'),cover=('cover','first')).reset_index()
    out=[]
    for t in thr:
        x=S[S.score>=t]; w=(x.cover==1).sum(); l=(x.cover==-1).sum(); out.append(f"≥{t}: {w}-{l} ({100*w/max(1,w+l):.1f}%)")
    x=S[S.score<=-thr[1]]; w=(x.cover==1).sum(); l=(x.cover==-1).sum(); out.append(f"≤−{thr[1]}: {w}-{l} ({100*w/max(1,w+l):.1f}%)")
    print(f"{label:<58} "+" | ".join(out))
print("=== Spot × period: do anchored cuts predict? (hit = cut direction matched outcome) ===")
for per,ss in [('2021–23',[2021,2022,2023]),('2024–25',[2024,2025])]:
    g=C[C.season.isin(ss)].groupby('spot').hit.agg(['size','mean']); print(per, {k:f"{v['mean']:.3f} (n={int(v['size'])})" for k,v in g.iterrows()})
print("\n=== Side-level walk-forward records. Baseline = all cuts ===")
side_eval(C,[2021,2022,2023],"baseline, 2021–23"); side_eval(C,[2024,2025],"baseline, 2024–25")
E=C.explode('traits')
def trait_z(seasons):
    g=E[E.season.isin(seasons)].groupby('traits').hit.agg(['size','mean']); g=g[g['size']>=300]; g['z']=(g['mean']-.5)/np.sqrt(.25/g['size']); return g
def filt_all(C,keep): return C[C.traits.apply(lambda ts: all(t in keep for t in ts))]
def filt_none(C,drop): return C[C.traits.apply(lambda ts: not any(t in drop for t in ts))]
print("\n--- Select traits on 2021–23, validate on 2024–25 ---")
za=trait_z([2021,2022,2023]); good=set(za[za.z>=2].index); bad=set(za[za.z<=-2].index)
print(f"good traits (z≥2 in 21–23): {len(good)}; bad (z≤−2): {len(bad)}")
side_eval(filt_all(C,good),[2024,2025],"only cuts whose traits are all 'good' (21–23) → 24–25")
side_eval(filt_none(C,bad),[2024,2025],"drop cuts touching a 'bad' trait (21–23) → 24–25")
print("\n--- Reverse: select on 2024–25, validate on 2021–23 ---")
zb=trait_z([2024,2025]); good2=set(zb[zb.z>=2].index); bad2=set(zb[zb.z<=-2].index)
side_eval(filt_all(C,good2),[2021,2022,2023],"only 'good' (24–25) → 21–23"); side_eval(filt_none(C,bad2),[2021,2022,2023],"drop 'bad' (24–25) → 21–23")
print("\n--- Family drops, selected on 2021–23 (Rest, Travel, EPA negative there) → 24–25 ---")
for fams in [['Rest'],['Travel'],['Last EPA / success'],['Rest','Travel'],['Rest','Travel','Last EPA / success']]:
    drop={k for k,f in FAM.items() if f in fams}; side_eval(filt_none(C,drop),[2024,2025],"drop "+", ".join(fams)+" → 24–25")
print("\n--- Traits consistent in BOTH periods (in-sample, ceiling only) ---")
both=set(za[za.z>=1.5].index)&set(zb[zb.z>=1.5].index); bothbad=set(za[za.z<=-1.5].index)&set(zb[zb.z<=-1.5].index)
print("consistently good:",sorted(both)); print("consistently bad:",sorted(bothbad))
side_eval(filt_all(C,both),[2021,2022,2023,2024,2025],"only consistently-good traits, all seasons (in-sample)")
side_eval(filt_none(C,bothbad),[2021,2022,2023,2024,2025],"drop consistently-bad traits, all seasons (in-sample)")
print("\n--- Structural filters (no trait selection) ---")
side_eval(C[C.n>=30],[2021,2022,2023,2024,2025],"n ≥ 30 only, all seasons")
side_eval(C[(np.minimum((C.p1-.5).abs(),(C.p2-.5).abs())>=.05)],[2021,2022,2023,2024,2025],"each half ≥5 pts off 50, all seasons")
side_eval(C[C.anchor==1],[2021,2022,2023,2024,2025],"line-bucket anchor only, all seasons")
side_eval(C[C.label.str.count(' \\+ ')==2],[2021,2022,2023,2024,2025],"triples only, all seasons")
side_eval(C[C.spot=='home fav'],[2021,2022,2023,2024,2025],"home favorites only, all seasons")
side_eval(C[C.spot=='road fav'],[2021,2022,2023,2024,2025],"road favorites only, all seasons")
side_eval(C[C.spot=='road dog'],[2021,2022,2023,2024,2025],"road dogs only, all seasons")
side_eval(C[C.spot=='home dog'],[2021,2022,2023,2024,2025],"home dogs only, all seasons")
