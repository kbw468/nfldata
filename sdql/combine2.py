import re,glob,math,sys,os,statistics as st
SP=os.path.dirname(os.path.abspath(__file__)); os.chdir(SP)
W=int(sys.argv[1])
def parse(block):
    out=[]
    for ln in block.split('\n'):
        mm=re.match(r'\| (.+?) \| (\d+)–(\d+)(?:–(\d+))? \| ([\d.]+)% \| (\d+) \|',ln)
        if mm: out.append((mm.group(1),int(mm.group(2)),int(mm.group(3)),float(mm.group(5))/100,int(mm.group(6))))
    return out
sit={}
for f in sorted(glob.glob(f'week{W}/2026_{W:02d}_*.md')):
    t=open(f).read(); game=re.search(r'# (\w+ at \w+)',t).group(1)
    for s in re.split(r'\n## ',t):
        m=re.match(r'([34])\. Sides — (\w+) ([−+][\d.]+)',s)
        if m:
            parts=s.split('Conditionals on those anchors'); A=parse(parts[0]); C=parse(parts[1]) if len(parts)>1 else []
            base={a[0]:a[3] for a in A}
            def anchor_of(label):
                for k in sorted(base,key=len,reverse=True):
                    if label.endswith(', '+k): return base[k]
                return A[0][3]
            ok=lambda c: not c[0].startswith('chain') and not c[0].startswith('without')
            adj=sum((c[3]-anchor_of(c[0]))*math.sqrt(c[4]) for c in C if c[4]>=20 and ok(c))
            fo=len([c for c in C if c[4]>=20 and ok(c) and c[3]-anchor_of(c[0])>=.08]); ag=len([c for c in C if c[4]>=20 and ok(c) and c[3]-anchor_of(c[0])<=-.08])
            chainbase={}
            for ln in s.split('\n'):
                mm=re.match(r'\| chain ([AB]) L(\d+) \| (.+?) \| (\d+)–(\d+)(?:–(\d+))? \| ([\d.]+)% \| (\d+) \|',ln)
                if not mm: continue
                tag,lv,pc,n=mm.group(1),int(mm.group(2)),float(mm.group(7))/100,int(mm.group(8))
                if lv==0: chainbase[tag]=pc; continue
                if tag not in chainbase or n<20: continue
                ex=pc-chainbase[tag]; adj+=ex*math.sqrt(n); fo+=ex>=.08; ag+=ex<=-.08
            for ln in s.split('\n'):
                mm=re.match(r"\| without (.+?) \| (\d+)–(\d+)(?:–(\d+))? \| ([\d.]+)% \| (\d+) \|",ln)
                if mm and int(mm.group(6))>=20 and 'A' in chainbase:
                    ex=float(mm.group(5))/100-chainbase['A']; adj+=ex*math.sqrt(int(mm.group(6))); fo+=ex>=.08; ag+=ex<=-.08
            sit[f"{m.group(2)} {m.group(3)}"]=(adj,fo,ag,game)
        m=re.match(r'5\. Total ([\d.]+)',s)
        if m:
            C=[]
            for ln in s.split('\n'):
                mm=re.match(r'\| (.+?) \| (\d+)–(\d+) \| ([\d.]+)% \| (\d+) \|',ln)
                if mm: C.append((mm.group(1),int(mm.group(2)),int(mm.group(3)),float(mm.group(4))/100,int(mm.group(5))))
            single={c[0]:c[3] for c in C if ',' not in c[0]}
            def base_(label):
                for p in [p.strip() for p in label.split(',')]:
                    if p in single and not p.startswith('total'): return single[p]
                return .495
            adj=0;fo=0;ag=0
            for c in C:
                if c[4]<20 or ',' not in c[0]: continue
                ex=c[3]-base_(c[0]); adj+=ex*math.sqrt(c[4]); fo+=ex>=.08; ag+=ex<=-.08
            sit[f"{game} over {m.group(1)}"]=(adj,fo,ag,game); sit[f"{game} under {m.group(1)}"]=(-adj,ag,fo,game)
sw=open(f'week{W}/Week{W}_2026_sweeps.md').read(); swp={}
for ln in sw.split('## 3.')[1].split('## 4.')[0].split('\n'):
    mm=re.match(r'- <span class=team>(\w+) ([−+][\d.]+)</span> \(([−+-][\d.]+)\): for — (.*?)\. Against — (.*?)\.$',ln)
    if mm:
        team,line,sc,fo,ag=mm.groups(); sc=float(sc.replace('−','-')); nf=0 if fo=='none' else fo.count('('); na=0 if ag=='none' else ag.count('(')
        swp[f"{team} {line}"]=(sc,nf,na)
        g=[v[3] for k,v in sit.items() if k.startswith(team+' ') and ' at ' not in k]
        if g:
            away,home=g[0].split(' at '); opp=home if team==away else away
            oline=line.replace('−','+') if line.startswith('−') else line.replace('+','−'); swp[f"{opp} {oline}"]=(-sc,na,nf)
for ln in sw.split('## 6.')[1].split('\n'):
    mm=re.match(r'- <span class=team>(\w+ at \w+) ([\d.]+)</span> \(([−+-][\d.]+)\): over — (.*?)\. Under — (.*?)\.$',ln)
    if mm:
        game,tot,sc,ov,un=mm.groups(); sc=float(sc.replace('−','-')); no=0 if ov=='none' else ov.count('('); nu=0 if un=='none' else un.count('(')
        swp[f"{game} over {tot}"]=(sc,no,nu); swp[f"{game} under {tot}"]=(-sc,nu,no)
sz={k:2*v[0] for k,v in sit.items()}; wz={k:v[0] for k,v in swp.items()}
def stdz(d_):
    vals=list(d_.values()); mu=st.mean(vals); sd=st.pstdev(vals) or 1; return {k:(v-mu)/sd for k,v in d_.items()}
def stdz_group(d_):
    out={}
    for grp in [lambda k:(' over ' in k or ' under ' in k), lambda k: not (' over ' in k or ' under ' in k)]:
        sub={k:v for k,v in d_.items() if grp(k)}
        if sub: out.update(stdz(sub))
    return out
S=stdz_group(sz); Wz=stdz_group(wz); rows=[]
for k in sorted(set(sit)|set(swp)):
    s=S.get(k); w=Wz.get(k); comb=((s or 0)+(w or 0))/(2 if (s is not None and w is not None) else 1)
    fo=(sit[k][1] if k in sit else 0)+(swp[k][1] if k in swp else 0); ag=(sit[k][2] if k in sit else 0)+(swp[k][2] if k in swp else 0)
    rows.append((comb,k,sz.get(k),wz.get(k),fo,ag,sit[k][3] if k in sit else k.split(' over ')[0].split(' under ')[0]))
rows.sort(key=lambda r:-r[0]); seen=set()
print("| # | Play | Combined | Situational z (vs anchor) | Sweep z | For / Against |\n|---|---|---|---|---|---|")
i=0
for r in rows:
    tag=(r[6],'tot' if (' over ' in r[1] or ' under ' in r[1]) else 'side')
    if tag in seen: continue
    seen.add(tag); i+=1; f=lambda v:'—' if v is None else f"{v:+.1f}"
    print(f"| {i} | {r[1]} | {r[0]:+.2f} | {f(r[2])} | {f(r[3])} | {r[4]} / {r[5]} |")
