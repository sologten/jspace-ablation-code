from pathlib import Path
import json,hashlib,random
from tokenizers import Tokenizer
T=Tokenizer.from_file('../dd26match/tokenizer.json')
rows=[r for c in 'ab' for r in json.load(open('sv26'+c+'.rows.json'))['rows']]
g=json.load(open('items.json'))
assert len(g)==142 and len(rows)==568
br=sorted(set(i for r in rows for fs in r['brforms'] for i in fs))
en=sorted(set(i for r in rows for fs in r['enforms'] for i in fs))
assert not set(br)&set(en)
skip=set(i for r in rows for i in r['ids'])|set(br)|set(en)
rng=random.Random(26612)
read=lambda i:T.decode([i])
def band(i):
    x=read(i)
    return (i//20000,x.startswith(' '),x.strip().isupper(),len(x.strip())//4)
from collections import defaultdict
byband=defaultdict(list)
for i in range(247000):
    text=read(i)
    if i not in skip and text.strip().isascii() and text.strip().isalpha():byband[band(i)].append(i)
ctl=[]
for i in br:
    opts=byband[band(i)]
    choices=[o for o in opts if o not in ctl]
    if not choices:
        choices=[o for k,vs in byband.items() if k[0:2]==band(i)[0:2] for o in vs if o not in ctl]
    ctl.append(rng.choice(choices))
assert len(set(ctl))==len(br)==149
# Matching by token ID band, leading space, capitals, approximate length
rr=random.Random(6752)
target={}
for split in [True,False]:
    for sh in (0,1):
        pages=[r['uid']for r in g if r['shard']==sh and r['pilot']==split]
        cc=[(i+sh)%2 for i in range(len(pages))]
        rr.shuffle(cc)
        target.update(zip(pages,cc))
plan=dict(target=target,bridge=br,placebo=ctl,answers=en,control_tokens=[read(i)for i in ctl])
Path('causal.json').write_text(json.dumps(plan,indent=1))
print(len(br),len(ctl),sum(target.values()),hashlib.sha256(Path('causal.json').read_bytes()).hexdigest())
