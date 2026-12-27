import re,sys,os,subprocess,statistics as st
SP=os.path.dirname(os.path.abspath(__file__)); os.chdir(SP)
W=sys.argv[1]; rows=[]
for ln in subprocess.run(['python3','combine2.py',W],capture_output=True,text=True).stdout.split('\n'):
    m=re.match(r'\| (\d+) \| (.+?) \| ([+-][\d.]+) \| (.+?) \| (.+?) \| (\d+) / (\d+) \|',ln)
    if m: rows.append([m.group(2),float(m.group(3)),m.group(4),m.group(5),int(m.group(6)),int(m.group(7))])
for grp in [lambda k:(' over ' in k or ' under ' in k), lambda k: not (' over ' in k or ' under ' in k)]:
    sub=[r for r in rows if grp(r[0])]; nb=[r[4]-r[5] for r in sub]; mu=st.mean(nb); sd=st.pstdev(nb) or 1
    for r in sub: r.append((r[4]-r[5]-mu)/sd); r.append((r[1]+r[6])/2)
rows.sort(key=lambda r:-r[7])
print('| # | Play | Score | Strength | Breadth for / against | Situational z | Sweep z |'); print('|---|---|---|---|---|---|---|')
for i,r in enumerate(rows,1): print(f'| {i} | {r[0]} | {r[7]:+.2f} | {r[1]:+.2f} | {r[4]} / {r[5]} | {r[2]} | {r[3]} |')
