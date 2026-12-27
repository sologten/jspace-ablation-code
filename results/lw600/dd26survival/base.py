from engine import *
bs=pack()
write({'meta':meta,'rows':flatten(bs)},'rows.json')
log('input batch',len(bs),sum(int(b.mask.sum())for b in bs),[len(b.rows)for b in bs])
start=0
if Path('cleanint.pt').exists():
    i,hh=get('cleanint.pt')
    start=i+1
    for b,h in zip(bs,hh):b.x=h
for i in range(start,64):
    m=layer(i)
    for b in bs:b.x=b.forward(m,b.x)
    if i in [26,28,29,30,31,34,38,42,46,50,54,58,59,62,63]:put([b.x for b in bs],'clean%d.pt'%i)
    if i in [11,23,28,39,51,59,63]:put((i,[b.x for b in bs]),'cleanint.pt')
    log('intact',i)
rows=[r for b in bs for r in score(b.rows,b.x[b.idx,b.last])]
write(rows,'clean.json')
log('completed clean',len(rows))
un=faster()
skips=[torch.cat([un(x).topk(10).indices for x in b.x[b.mask].split(512)])for b in bs]
put(skips,'excl.pt')
log('END clean')
