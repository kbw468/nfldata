import sys,os,pickle,warnings; warnings.filterwarnings('ignore')
SP=os.path.dirname(os.path.abspath(__file__)); os.chdir(SP); sys.path.insert(0,SP)
W=int(sys.argv[1]); src=open('gen.py').read(); pre=src[:src.index('# ---------------- per game')]; sys.argv=['gen.py',str(W)]; exec(pre)
import pandas as pd, numpy as np
from features import side_X
M=pickle.load(open('model.pkl','rb')); m,mu,sd,cols=M['side']
c=cur[cur.line.notna()].copy(); X=side_X(c,T,tt).reindex(columns=cols).fillna(0); Xs=(X-mu)/sd; c['p']=m.predict_proba(Xs)[:,1]
c['site']=np.where(c.neutral,'neutral',np.where(c.home,'home','road'))
out=c[['game_id','gameday','weekday','team','opp','site','line','p']].sort_values('p',ascending=False)
print("| Side | Spot | Day | p(cover) | Label |\n|---|---|---|---|---|")
for _,r in out.iterrows(): print(f"| {r.team} {sline(r.line)} | {r.site} vs {r.opp} | {r.weekday} | {r.p:.3f} | {'PLAY' if r.p>=0.57 else 'lean' if r.p>=0.53 else ''} |")
