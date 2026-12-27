"""Natural causal targets, conditioning extra changes on the actual ten reset coordinates."""
from signals import *

def basis(rows,A,plan):
    keys=torch.tensor([r['br'] for r in rows],device=device)
    ids,inv=torch.unique(keys,return_inverse=True)
    v=directions(ids,A)[inv]
    def qr(x):return torch.linalg.qr(x.transpose(-1,-2),mode='reduced').Q.transpose(-1,-2).contiguous()
    b=qr(v)
    bs={k:qr(directions(torch.tensor(plan[k],device=device),A)) for k in ['bridge','placebo']}
    bs['two']=b.repeat_interleave(18,dim=0)
    return bs,v[:,0]-v[:,1]

def coeffprod(x,B):return (B@x[...,None])[...,0] if B.ndim==3 else x@B.T
def projectU(x,B):return (B.transpose(1,2)@coeffprod(x,B)[...,None])[...,0] if B.ndim==3 else (x@B.T)@B
def projectC(x,C,eps=1e-6):
    r=C@x[...,None]
    M=C@C.transpose(1,2)
    sol=torch.linalg.solve_ex(M+eps*torch.eye(10,device=device),r)[0]
    return (C.transpose(1,2)@sol)[...,0]
def update(d,B,picked,A):
    """P_{(I-P_C)U}d = P_U d + P_{(I-P_U)C} d - P_C d; all d flattened by token."""
    u,inv=torch.unique(picked,return_inverse=True)
    atoms=directions(u,A)
    pc=[];viol=[]
    for j in range(0,len(d),128):
        C=atoms[inv[j:j+128]]
        h=d[j:j+128]
        cc=projectC(h,C)
        if B is None:
            y=h-cc
        else:
            U=B[j:j+128] if B.ndim==3 else B
            perp=C-(C@U.transpose(-1,-2))@U
            # Explicitly zero exact overlaps and suppress numerical rank artifacts.
            perp[perp.square().sum(-1)<1e-8]=0
            y=projectU(h,U)+projectC(h,perp)-cc
        pc.append(y)
        viol.append(projectC(y,C).square().sum())
    change=torch.cat(pc)
    assert torch.isfinite(change).all()
    return change,float(torch.stack(viol).sum()/change.square().sum().clamp_min(1e-14))
def edit(arms,states,picked,natural,i,A,bs,contrast):
    # natural = self, same-ending alternative, self at opposite ending, alternative at opposite ending
    x,o,u,v=[k.flatten(0,1).float() for k in natural]
    targets={'mean':(x+o)/2,'flip':x+((o-x)+(v-u))/2,'other':x+(v-u)}
    records={}
    norms={}
    for k,arm in enumerate(arms):
        if arm in ['noop','same'] or (i>38 and arm[:4]!='mean'): continue
        op,which=arm.split('_')
        B=bs.get(which)
        h=states[k].flatten(0,1).float()
        t=targets[op]
        d=t-h
        z,leak=update(d,B,picked[k].flatten(0,1),A)
        if which=='bridge':norms[op]=z.norm(dim=1)
        if which=='placebo':
            size=z.norm(dim=1)
            z=z*(norms[op]/size.clamp_min(1e-9))[:,None]
        out=(h+z).to(dt)
        states[k]=out.view_as(states[k])
        act=out.float()-h
        after=out.float()-t
        def normsq(a):return float(a.square().sum())
        stats=dict(change=normsq(act),requested=normsq(z),leak=leak,base=normsq(x))
        # Relative to the unedited trajectory, how much of the intended change failed to happen?
        for name,U in [('names',bs['two']),('library',bs['bridge'])]:
            for name2,vec in [('want',x-t),('left',after),('prior',d)]:
                stats[name+'_'+name2]=normsq(coeffprod(vec,U))
        for name2,vec in [('want',x-t),('left',after),('prior',d)]:
            q=(vec.view(-1,18,vec.shape[1])*contrast[:,None]).sum(-1)
            stats['contrast_'+name2]=normsq(q)
            stats['cue_'+name2]=normsq(q[:,0])
        records[arm]=stats
    return records
