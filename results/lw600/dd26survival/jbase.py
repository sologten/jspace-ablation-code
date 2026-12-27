from signals import *
from types import SimpleNamespace
bs=pack()
skips=get('excl.pt')
exclusions=torch.cat(skips)
counts=[int(b.mask.sum())for b in bs]
c=torch.cat([b.cls[b.mask]for b in bs])
rep=repids(bs)
J=setup()
log('input',len(rep),'unique prefixes',len(rep.unique()))
start=max([28]+[i for i in range(29,64)if Path('post%d.pt'%i).exists()])
for b,h in zip(bs,get('post%d.pt'%start if start>28 else 'clean28.pt')):b.x=h
for i in range(start+1,64):
    m=layer(i)
    for b in bs:b.x=b.forward(m,b.x)
    log('block',i)
    if i<=59:
        A=J[i].to(device).float()
        q=torch.cat([atq(b,b.x) for b in bs])
        x=torch.cat([b.x[b.mask]for b in bs])
        y,ids=cut(x,c,exclusions,i,A,rep=rep)
        if i in (29,44,59):
            sl=torch.arange(0,len(x),max(1,len(x)//144))[:144]
            d=SimpleNamespace(mask=torch.ones(len(sl),dtype=torch.bool,device=device),cls=c[sl],skip=exclusions[sl])
            z=jcut(x[sl].clone(),d,A,i)
            log('reference diff',i,float((y[sl]-z).abs().max()))
            assert torch.equal(y[sl],z)
        for b,h in zip(bs,y.split(counts)):b.x[b.mask]=h
        picked=list(ids.split(counts))
        put(picked,'picked%d.pt'%i)
        write(audit(bs,i,A,q,picked,skips),'audit%d.json'%i)
        del x,y,A
    put([b.x for b in bs],'post%d.pt'%i)
    log('saved',i)
rows=[r for b in bs for r in score(b.rows,b.x[b.idx,b.last])]
write(rows,'J.json')
write({'uid':[r['uid']for r in flatten(bs)],'data':{i:json.load(open('audit%d.json'%i)) for i in range(29,60)}},'audit.json')
import zipfile
with zipfile.ZipFile('observed.zip','w',zipfile.ZIP_DEFLATED) as zipout:
    for p in ['rows.json','audit.json','clean.json','J.json']:zipout.write(p)
log('END J')
