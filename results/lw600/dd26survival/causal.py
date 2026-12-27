from target import *
from types import SimpleNamespace
plan=json.load(open('causal.json'))
assert hashlib.sha256(Path('causal.json').read_bytes()).hexdigest()=='8485b2e0a874e6e0e9b71b40e27257a272625d4bef29659656034efbba3e46e4'
bs=pack()
rr=flatten(bs)
allidx=[j for j,r in enumerate(rr) if r['mid']==plan['target'][r['page']]]
ix=torch.tensor([j for j in allidx if not rr[j]['pilot']],device=device)
check=torch.tensor([j for j in allidx if rr[j]['pilot']][:4],device=device)
assert len(ix)==94 and all(r['index']==j%4 and len(r['ids'])==r['cue']+18 for j,r in enumerate(rr))
rows=[rr[j]for j in ix.tolist()]
opt=sys.argv[1] if len(sys.argv)>1 else 'causal'
if opt=='test':
    ix=check
    rows=[rr[j]for j in ix.tolist()]
arms0=['mean_two','mean_bridge','mean_placebo','flip_two','flip_bridge','flip_placebo','flip_all','other_two']
jobs=[(j,Batch(rows[j:j+4]))for j in range(0,len(rows),4)]
auditbatch=Batch([rr[j] for j in check.tolist()])
def query(h,b):
    a=torch.tensor([r['cue']for r in b.rows],device=device)
    return h[b.idx[:,None],a[:,None]+torch.arange(18,device=device)]
def flatq(what):
    out=[]
    for x,b in zip(what,bs):
        u=x.new_zeros(*b.mask.shape,10)
        u[b.mask]=x
        out.append(query(u,b))
    return torch.cat(out)
def getpost(i):
    tensors=get('post%d.pt'%i)
    return torch.cat([F.pad(x,(0,0,0,maxt-x.shape[1])) for x in tensors])
maxt=max(b.x.shape[1] for b in bs)
def queryall(states):
    return torch.cat([query(h,b)for b,h in zip(bs,states.split([len(b.rows)for b in bs]))])
skip=flatq(get('excl.pt'))
cls=torch.ones(18,dtype=torch.long,device=device)
cls[-1]=2
def block(i,prev,states,noop):
    # Each arm shares exactly the same prefix up to the intervention, so compute dense
    # mappings of that prefix once per example and discard unused prefix MLP outputs.
    m=layer(i)
    dense={id(w):w.float() for w in m.parameters()if w.ndim==2}
    def run(b,key,tails):
        a,n=tails.shape[:2]
        t=b.x.shape[1]
        qpos=torch.tensor([r['cue'] for r in b.rows],device=device)
        start=int(qpos.min())
        pos=qpos[:,None]+torch.arange(18,device=device)
        x=prev[key,:t][None].expand(a,-1,-1,-1).clone()
        x[:,b.idx[:,None],pos]=tails
        native=F.linear
        def cheap(v,w,bias=None):
            if w.dtype!=dt or id(w) not in dense:return native(v,w,bias)
            share=v.ndim==3 and v.shape[:2]==(n*a,t) and a>1
            p=torch.cat([v[:n].flatten(0,1),v[n:,start:].flatten(0,1)]) if share else v
            y=raw_linear(p.float(),dense[id(w)],bias.float() if bias is not None else None).to(dt)
            if not share:return y
            u=y[:n*t].reshape(n,t,-1)
            out=u.repeat(a,1,1)
            out[n:,start:]=y[n*t:].reshape((a-1)*n,t-start,-1)
            return out
        origmlp=m.mlp.forward
        def mlp(z):
            return F.pad(origmlp(z[:,start:]),(0,0,start,0))
        try:
            m.mlp.forward=mlp
            F.linear=cheap
            pe=tuple(v.repeat(a,1,1)for v in b.pe)
            out=m(x.flatten(0,1),position_embeddings=pe,position_ids=b.pos.repeat(a,1),attention_mask=None,past_key_values=None,use_cache=False)
            if isinstance(out,tuple):out=out[0]
            return out.reshape(a,n,t,-1)[:,b.idx[:,None],pos]
        finally:
            m.mlp.forward=origmlp
            F.linear=native
    nstates=torch.empty_like(states)
    for j,b in jobs:
        end=j+len(b.rows)
        nstates[:,j:end]=run(b,ix[j:end],states[:,j:end])
    control=run(auditbatch,check,torch.stack([noop,noop]))
    assert torch.equal(control[0],control[1])
    return nstates,control[0]
J=setup()
stats={}
ck=opt+'.pt'
if Path(ck).exists():start,states,noop,stats,arms=get(ck)
else:start=28;arms=list(arms0)
log('init',start,len(ix),arms)
prev=getpost(start)if start>28 else None
for i in range(start+1,64):
    now=getpost(i)
    natural=queryall(now)
    if i==29:
        states=natural[ix].repeat(len(arms),1,1,1)
        noop=natural[check]
    else:
        states,noop=block(i,prev,states,noop)
        log('block',i)
    prev=now
    stats[i]={}
    if i<=59:
        A=J[i].to(device).float()
        if i==29:
            p=flatq(get('picked29.pt'))[ix].repeat(len(arms),1,1,1)
        else:
            total=states.shape[0]*len(ix)
            hv=torch.cat([states.flatten(0,1),noop])
            z,p=cut(hv.reshape(-1,hv.shape[-1]),cls.repeat(len(hv)),torch.cat([skip[ix].repeat(len(arms),1,1),skip[check]]).flatten(0,1),i,A)
            states=z[:total*18].reshape_as(states)
            noop=z[total*18:].reshape_as(noop)
            p=p[:total*18].view(*states.shape[:3],10)
            del z,hv
        b,c=basis(rows,A,plan)
        stats[i].update(edit(arms,states,p,[natural[ix^k]for k in (0,2,1,3)],i,A,b,c))
        del p,A,b,c
    if i==38:
        arms.append('same')
        states=torch.cat([states,natural[ix^2].unsqueeze(0)])
    err=float((noop.float()-natural[check].float()).norm()/natural[check].float().norm())
    stats[i]['relative_replay_error']=err
    log('step',i,'replay',err)
    assert torch.isfinite(states).all()
    write(stats,opt+'-diagnostics.json')
    if i in (29,30,31,34,38,41,45,49,53,57,59,63):put((i,states,noop.clone(),stats,arms),ck)
    if opt=='test' and i==30:break
if opt!='test':
    ans={name:score(rows,y[:,-1]) for name,y in zip(arms,states)}
    ans['noop']=score(auditbatch.rows,noop[:,-1])
    write(ans,opt+'.results.json')
    import zipfile
    with zipfile.ZipFile(opt+'.zip','w',zipfile.ZIP_DEFLATED)as f:
        for s in (opt+'.results.json',opt+'-diagnostics.json'):f.write(s)
    log('END',opt)
