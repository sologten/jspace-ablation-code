"""Implement the original J intervention and audit its action in the same state."""
from engine import *
GRID=[29,30,31,34,38,42,46,50,54,58,59]
def setup():
    global un,valid,J
    un=faster()
    jsetup()
    valid=ns['valid']
    J=ns['J']
    muJ.update(get('muJ.pt'))
    return J
def directions(ids,A):
    return F.normalize((W[ids].float()*gain)@A,dim=-1)
def select(x,exclusions,A):
    chunks=[]
    for a in range(0,len(x),512):
        v=un(x[a:a+512].float()@A.T)
        v[:,~valid]=-torch.inf
        v.scatter_(1,exclusions[a:a+512],-torch.inf)
        chunks.append(v.topk(10).indices)
        del v
    return torch.cat(chunks)
def project(x,c,ids,i,A):
    u,inv=torch.unique(ids,return_inverse=True)
    atoms=directions(u,A)
    r=x.float()-muJ[i][c]
    out=[]
    for s in range(0,len(r),128):
        V=atoms[inv[s:s+128]]
        G=V@V.transpose(1,2)
        rhs=V@r[s:s+128,:,None]
        coeff=torch.linalg.solve_ex(G+torch.eye(10,device=device)*1e-6,rhs)[0]
        out.append((V.transpose(1,2)@coeff)[...,0])
    return x-torch.cat(out).to(dt)
def cut(x,c,exclusions,i,A,rep=None):
    if rep is None:
        ids=select(x,exclusions,A)
        return project(x,c,ids,i,A),ids
    same=(x==x[rep]).all(1)&(c==c[rep])&(exclusions==exclusions[rep]).all(1)
    keep,inv=torch.unique(torch.where(same,rep,torch.arange(len(rep),device=device)),return_inverse=True)
    assert torch.equal(x[keep][inv],x) and torch.equal(exclusions[keep][inv],exclusions)
    ids=select(x[keep],exclusions[keep],A)
    out=project(x[keep],c[keep],ids,i,A)
    return out[inv],ids[inv]
def repids(bs):
    table={}
    ids=[]
    for r in flatten(bs):
        p=()
        for t in r['ids']:
            p+=t,
            ids.append(table.setdefault(p,len(ids)))
    return torch.tensor(ids,device=device)
def probes(rows):
    return torch.tensor([[r['cue'],r['end'],len(r['ids'])-1]for r in rows],device=device)
def atq(b,h):
    return h[b.idx[:,None],probes(b.rows)]
def atqflat(b,t):
    return t[(b.mask.flatten().long().cumsum(0)-1).view_as(b.mask)[b.idx[:,None],probes(b.rows)]]
def audit(bs,i,A,pre,ids,skips):
    rows=flatten(bs)
    post=torch.cat([atq(b,b.x) for b in bs])
    sel=torch.cat([atqflat(b,k)for b,k in zip(bs,ids)])
    spare=torch.cat([atqflat(b,k)for b,k in zip(bs,skips)])
    ck=Path('clean%d.pt'%i)
    hs={'pre':pre,'post':post}
    if ck.exists():hs['clean']=torch.cat([atq(b,x)for b,x in zip(bs,get(str(ck)))])
    values={}
    for kind in ('br','en'):
        nouns=torch.tensor([r[kind]for r in rows],device=device)
        u,inv=torch.unique(nouns,return_inverse=True)
        vec=directions(u,A)[inv]
        v=vec[:,0]-vec[:,1]
        # Raw unit-row differences (residual units) and difference of unnormalized J scores
        for label,h in hs.items():
            values[label+'_'+kind]=(h.float()*v[:,None,:]).sum(-1).cpu().tolist()
        for name,lst in [('sel',sel),('skip',spare)]:
            values[name+'_'+kind]=(lst[:,:,None,:]==nouns[:,None,:,None]).any(-1).int().cpu().tolist()
            values[name+'_'+kind+'forms']=[[[int(not set(q).isdisjoint(ids))for ids in r[kind+'forms']]for q in ss]for r,ss in zip(rows,lst.cpu().tolist())]
        delta=post.float()-pre.float()
        diff=pre.float()-muJ[i][torch.tensor([1,1,2],device=device)]
        values['offset_'+kind]=((diff@vec.transpose(1,2))).cpu().tolist()
        values['resid_'+kind]=(((diff+delta)@vec.transpose(1,2))).cpu().tolist()
    return values
