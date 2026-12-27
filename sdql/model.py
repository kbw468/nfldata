import sys,os,math,warnings,pickle; warnings.filterwarnings('ignore')
SP=os.path.dirname(os.path.abspath(__file__)); os.chdir(SP); sys.path.insert(0,SP)
src=open('gen.py').read(); pre=src[:src.index('# ---------------- per game')]; sys.argv=['gen.py','9']; exec(pre)
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from features import side_X
ALL=d[(d.season<=2025)&(d.cover.notna())&(d.cover!=0)&(d.week>=2)].copy()
X=side_X(ALL,T,tt); y=(ALL.cover==1).astype(int).values; tr=(ALL.season<=2020).values; te=(ALL.season>=2021).values
mu=X[tr].mean(); sd=X[tr].std().replace(0,1); Xs=(X-mu)/sd
res=[]
for C in [0.01,0.03,0.1,0.3,1.0]:
    m=LogisticRegression(C=C,max_iter=3000).fit(Xs[tr],y[tr]); p=m.predict_proba(Xs[te])[:,1]; res.append((C,log_loss(y[te],p),roc_auc_score(y[te],p),m))
base_ll=log_loss(y[te],np.full(te.sum(),y[tr].mean()))
print("SIDES — train n=%d, test n=%d, baseline logloss %.4f"%(tr.sum(),te.sum(),base_ll))
for C,ll,auc,_ in res: print(f"  C={C:<5} logloss {ll:.4f} ({ll-base_ll:+.4f})  AUC {auc:.3f}")
C,ll,auc,m=min(res,key=lambda r:r[1]); p=m.predict_proba(Xs[te])[:,1]; T_=ALL[te].copy(); T_['p']=p
for thr in [0.53,0.55,0.57,0.60]:
    pk=T_[T_.p>=thr]; w=(pk.cover==1).sum(); l=(pk.cover==-1).sum(); print(f"  p>={thr}: {w}-{l} ({100*w/max(1,w+l):.1f}%, n={w+l})")
pickle.dump(dict(side=(m,mu,sd,list(X.columns))),open('model.pkl','wb')); print('saved')
