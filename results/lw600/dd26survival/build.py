from pathlib import Path
import json,random,hashlib,re
from tokenizers import Tokenizer
def read(p):return json.loads(Path(p).read_text())
T=Tokenizer.from_file('../dd26match/tokenizer.json')
def ids(s):return T.encode(s).ids
xs=read('../dd25side/stories.json')
rows=[]
for t in xs:
    c=t['asked']
    chain=t['chains']
    b=[chain[j^c][2] for j in (0,1)]
    ends=[chain[j^c][3] for j in (0,1)]
    if not all(len(ids(' '+w))==1 for w in b+ends):
        print('unaligned',t['id'],b)
        continue
    order=''.join(str(x['link'])for x in t['sentences'] if x['chain']==c)
    texts=[]
    for flip in range(2):
        for reverse in range(2):
            ss=[]
            for x in t['sentences']:
                link,j,s=x['link'],x['chain']^c,x['text']
                if link==2 and flip:
                    assert s.count(b[j])==1
                    s=s.replace(b[j],b[1-j])
                if link==3 and reverse:
                    assert s.count(ends[j])==1
                    s=s.replace(ends[j],ends[1-j])
                ss.append(s)
            texts.append(' '.join(ss)+'\n\nQuestion: '+t['questions']['3']+'\nAnswer with one word.')
    assert texts[0].startswith(t['story'])
    tokens=list(map(ids,texts))
    assert len(set(map(len,tokens)))==1
    diff=lambda i,j:[k for k,(a,b) in enumerate(zip(tokens[i],tokens[j])) if a!=b]
    assert len(diff(0,2))==2 and len(diff(0,1))==2 and len(diff(0,3))==4
    assert not(set(b)&set(ends))
    rows.append(dict(uid=t['id'],schema=t['schema'],order=order,source=chain[c][0],first=chain[c][1],bridge=b,ends=ends,texts=texts))
rng=random.Random(261226)
groups=[[],[]]
for schema in sorted(set(x['schema'] for x in rows)):
    for order in sorted(set(x['order'] for x in rows)):
        g=[x for x in rows if x['schema']==schema and x['order']==order]
        rng.shuffle(g)
        q=int(len(groups[0])>len(groups[1]))
        for i,x in enumerate(g):
            x['pilot']=i<2
            groups[(i+q)%2].append(x)
for i,g in enumerate(groups):
    rng.shuffle(g)
    print(i,len(g),sum(x['pilot'] for x in g))
    for j,x in enumerate(g):x['shard']=i
Path('items.json').write_text(json.dumps(groups[0]+groups[1],indent=1))
print('Item SHA256',hashlib.sha256(Path('items.json').read_bytes()).hexdigest())
