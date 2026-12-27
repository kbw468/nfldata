import pickle, pandas as pd, numpy as np, re, sys
C=pd.DataFrame(pickle.load(open('pairscore_cuts.pkl','rb')),columns=['season','week','gid','team','label','w','l','n','p1','p2','ex','apc','anchor','cover','home','fav'])
C['dir']=np.sign(C.ex); C['hit']=(C.dir==C.cover).astype(int); C['traits']=C.label.str.split(' \\+ ')
C['order']=C.traits.str.len()
FAM={}
exec(open('sweep.py').read().split('FAMILIES=')[1].split('\nEXTRA=')[0].join(['FAMILIES=','']) )
for fam,ks in FAMILIES.items():
    for k in ks: FAM[k]=fam
FAM.update({'outdoors':'Venue','dome':'Venue'})
def z(h,n): return (h-.5)/np.sqrt(.25/n)
def table(df,key,minn=200):
    g=df.groupby(key).agg(cuts=('hit','size'),hit=('hit','mean')); g=g[g.cuts>=minn]; g['z']=z(g.hit,g.cuts); return g.sort_values('z',ascending=False)
SEL=C[C.season<=2023]; VAL=C[C.season>=2024]
print("=== All seasons 2021–25: cut-direction hit rate (cut says side covers/misses vs outcome) ===")
print(f"all cuts: {C.hit.mean():.4f} n={len(C)} | pairs {C[C.order==2].hit.mean():.4f} n={(C.order==2).sum()} | triples {C[C.order==3].hit.mean():.4f} n={(C.order==3).sum()}")
print("\nby |excess| band:")
C['exb']=pd.cut(C.ex.abs(),[0,.05,.08,.12,.2,1],labels=['<5','5–8','8–12','12–20','20+']); print(table(C,'exb',1).round(4).to_string())
print("\nby n band:"); C['nb']=pd.cut(C.n,[0,20,30,45,70,1000],labels=['15–20','21–30','31–45','46–70','70+']); print(table(C,'nb',1).round(4).to_string())
print("\nby halves strength (min of |p1−.5|,|p2−.5|):"); C['hs']=pd.cut(np.minimum((C.p1-.5).abs(),(C.p2-.5).abs()),[-.001,.02,.05,.1,.5],labels=['<2','2–5','5–10','10+']); print(table(C,'hs',1).round(4).to_string())
print("\nby anchor index:"); print(table(C,'anchor',1).round(4).to_string())
print("\nby home/fav:"); C['spot']=np.where(C.home,'home','road')+' '+np.where(C.fav,'fav','dog'); print(table(C,'spot',1).round(4).to_string())
E=C.explode('traits'); E['fam']=E.traits.map(FAM).fillna('other')
print("\n=== Per FAMILY, selection seasons 2021–23 vs validation 2024–25 ===")
a=table(E[E.season<=2023],'fam',1); b=table(E[E.season>=2024],'fam',1); print(a.join(b,lsuffix='_21_23',rsuffix='_24_25').round(4).to_string())
print("\n=== Per TRAIT, selection 2021–23 (cuts ≥ 300), sorted by z ===")
a=table(E[E.season<=2023],'traits',300); b=table(E[E.season>=2024],'traits',1).reindex(a.index); j=a.join(b,lsuffix='_21_23',rsuffix='_24_25'); j['fam']=j.index.map(FAM)
pd.set_option('display.width',200); print(j.round(4).to_string())
j.to_csv('cutgrade_traits.csv')
