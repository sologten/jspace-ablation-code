from pathlib import Path
import json,os,hashlib
def make(tok):
    raw=Path('items.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='a98ea9b0ab33f6b4731a8ac6adaf0c4d3f54a1daab5de810d3900f9ba14c62f4'
    def ids(s):return tok.encode(s,add_special_tokens=False)
    def labels(s):
        forms=[s,s.lower(),s.capitalize(),s.upper()]
        if s=='gray':forms+=['grey','Grey','GREY']
        return sorted(set(t[0] for a in forms for sp in ['',' '] if len(t:=ids(sp+a))==1))
    out=[]
    for t in json.loads(raw):
        if int(os.environ['SHARD'])!=t['shard']:continue
        def chat(s):return tok.apply_chat_template([dict(role='user',content=s)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        x=[ids(chat(s)) for s in t['texts']]
        assert len({len(v) for v in x})==1
        def dif(i,j):return [k for k,(u,v) in enumerate(zip(x[i],x[j])) if u!=v]
        a=dif(0,2);b=dif(0,1)
        assert len(a)==2 and len(b)==2 and len(dif(0,3))==4
        target=t['source']
        text=chat(t['texts'][0])
        q=text.rindex('Question:')
        s=text.index(target,q)
        enc=tok(text,return_offsets_mapping=True,add_special_tokens=False)
        def last(p):return max(i for i,(lo,hi) in enumerate(enc.offset_mapping) if lo<=p<hi)
        cue=last(s+len(target)-1)
        end=last(text.index('?',s))
        br=[ids(' '+w)[0] for w in t['bridge']]
        en=[ids(' '+w)[0] for w in t['ends']]
        assert set(x[0][p] for p in a)==set(br) and set(x[0][p] for p in b)==set(en)
        for j,row in enumerate(x):
            mid=j//2
            y=mid^(j%2)
            out.append(dict(uid=t['uid']+'_'+str(j),page=t['uid'],index=j,task=t['schema'],order=t['order'],pilot=t['pilot'],ids=row,
                labels=labels(t['ends'][y]),foils=labels(t['ends'][1-y]),single=True,
                mid=mid,y=y,br=br,en=en,brforms=[labels(w) for w in t['bridge']],enforms=[labels(w) for w in t['ends']],
                source=ids(' '+target),first=ids(' '+t['first']),cue=cue,end=end,changed=a,assigned=b))
    assert len(out)==284
    return out
