import pandas as pd, numpy as np
def side_X(x,T,tt):
    F={}
    for k in T:
        try: F[k]=tt(x,k).astype(int)
        except Exception: F[k]=0
    F['home']=(x.home&~x.neutral).astype(int); F['neutral']=x.neutral.astype(int); F['fav']=x.fav.astype(int)
    la=x.line.abs(); F['line_1_3']=((la>0)&(la<=3)).astype(int); F['line_3.5_6.5']=((la>=3.5)&(la<=6.5)).astype(int); F['line_7_9.5']=((la>=7)&(la<=9.5)).astype(int); F['line_10p']=(la>=10).astype(int); F['pick']=(la==0).astype(int)
    for s_ in ['Thursday night','Sunday early window','Sunday late window','Sunday night','Monday night']: F['slot:'+s_]=(x.slot==s_).astype(int)
    F['dome']=x.dome.astype(int); F['division']=x.dv.astype(int); F['week']=x.week
    for k in ['off a loss as home favorite','bye next week','2nd straight home game','off a win by 20+','rest edge ≥3 days','rest deficit ≥3 days','off a bye','opponent off a bye','trip 200–1000 mi','TO ≤1 last','off EPA ≥ +8 last','off EPA ≤0 last','allowed ≥27 last','opponent off a win','opponent off a loss','next game is home non-division']:
        F['fav×'+k]=(F[k]*F['fav']); F['home×'+k]=(F[k]*F['home'])
    return pd.DataFrame(F,index=x.index).fillna(0)
