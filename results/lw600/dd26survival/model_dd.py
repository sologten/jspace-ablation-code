"""BF16 block streaming, adapted from run62f_engine. Right padding, causal attention."""
import json,time,os,math,hashlib
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F,transformers
from huggingface_hub import hf_hub_download,snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer,Qwen3_5RMSNorm,Qwen3_5TextConfig,Qwen3_5TextRotaryEmbedding
from labels import make

T=time.time()
def log(*a):print(round(time.time()-T,2),*a,flush=True)
torch.set_grad_enabled(False)
torch.set_num_threads(2)
torch.manual_seed(2512)
model='Qwen/Qwen3.6-27B'
rev='1cda14dd71a3f47115850eb790f416f165da1cb5'
lensrev='d2527c3cdbaa60dd4b65cbca1604921f044e989a'
D=Path(snapshot_download(model,revision=rev,allow_patterns=["*.safetensors","*.json","*.jinja","*.txt"],local_files_only=True))
files=json.loads((D/'model.safetensors.index.json').read_text())['weight_map']
pre='model.language_model.'
conf=Qwen3_5TextConfig(**json.loads((D/'config.json').read_text())['text_config'])
conf._attn_implementation='sdpa'
device='cuda'
dt=torch.bfloat16
assert torch.cuda.is_bf16_supported() and conf.num_hidden_layers==64
attn=[i for i,v in enumerate(conf.layer_types) if v=='full_attention']
assert set(range(15,52,4)).issubset(attn)
rope=Qwen3_5TextRotaryEmbedding(config=conf).to(device)
tok=AutoTokenizer.from_pretrained(str(D),local_files_only=True)
sets=make(tok)
mem=torch.cuda.get_device_properties(0).total_memory/(2**30)
meta=dict(model=model,rev=rev,lens=lensrev,dtype=str(dt),gpu=torch.cuda.get_device_name(),mem=mem,torch=str(torch.__version__),transformers=transformers.__version__,sha={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*[Path(s) for s in ('items.json','model_dd.py','labels.py','base.py','engine.py','muJ.pt')]]})
log(meta)
def tensor(k,cpu=False):
    with safe_open(D/files[k],framework='pt',device='cpu') as f:
        t=f.get_tensor(k)
        return t if cpu else t.to(device,non_blocking=True)
cache={}
def layer(i):
    if i in cache:return cache[i]
    with torch.device('meta'):m=Qwen3_5DecoderLayer(conf,i)
    p=pre+f'layers.{i}.'
    weights={k[len(p):]:tensor(k) for k in files if k.startswith(p)}
    assert weights['mlp.down_proj.weight'].dtype==dt
    m.load_state_dict(weights,strict=True,assign=True)
    m.eval()
    if mem>73:cache[i]=m
    return m
W=tensor('lm_head.weight')
E=tensor(pre+'embed_tokens.weight')
norm=Qwen3_5RMSNorm(conf.hidden_size,eps=conf.rms_norm_eps)
norm.load_state_dict(dict(weight=tensor(pre+'norm.weight')),assign=True)
gain=1+norm.weight.float()
def unembed(x):return F.linear(norm(x.to(dt)),W).float()
def score(rows,h):
    out=[]
    for offset in range(0,len(rows),64):
        z=unembed(h[offset:offset+64]).cpu()
        assert torch.isfinite(z).all()
        for x,v in zip(rows[offset:offset+64],z):
            pred=int(v.argmax())
            labs=x['labels']
            m=float(v[labs].max())
            foils=x['foils']
            odds=float(v[labs].logsumexp(0)-v[foils].logsumexp(0)) if foils else None
            v[labs]=-float('inf')
            out.append(dict(uid=x['uid'],task=x['task'],ok=int(pred in labs),pred=pred,word=tok.decode([pred]),single=x['single'],foil=int(pred in foils),margin=m-float(v.max()),odds=odds))
    return out
class Batch:
    def __init__(self,rows):
        self.rows=rows
        n=len(rows)
        t=max(len(r['ids']) for r in rows)
        ids=torch.tensor([r['ids']+[tok.pad_token_id]*(t-len(r['ids'])) for r in rows],device=device)
        self.last=torch.tensor([len(r['ids'])-1 for r in rows],device=device)
        self.idx=torch.arange(n,device=device)
        self.pos=torch.arange(t,device=device)[None].expand(n,-1)
        self.mask=self.pos<=self.last[:,None]
        self.cls=torch.where(self.pos==0,0,torch.where(self.pos==self.last[:,None],2,1))
        self.x=E[ids]
        self.pe=rope(self.x,self.pos.unsqueeze(0).expand(3,-1,-1))
    def forward(self,m,h):
        y=m(h,position_embeddings=self.pe,position_ids=self.pos,attention_mask=None,past_key_values=None,use_cache=False)
        return y[0] if isinstance(y,tuple) else y
def batches(rows):
    rows=sorted(rows,key=lambda r:len(r['ids']))
    out=[]
    while rows:
        n=min(64,len(rows))
        while len(rows[n-1]['ids'])*n>4800:n-=1
        out.append(Batch(rows[:n]))
        rows=rows[n:]
    return out
muK={}
muJ={}
def calibrate():
    bs=batches(sets['cal'])
    for i in range(60):
        m=layer(i)
        sums=[]
        hs=[]
        if i in attn:
            def collect(mod,args,y):
                assert y.shape[-2:]==(4,256)
                sums.append((y.float()*b.mask[...,None,None]).sum((0,1)))
            handle=m.self_attn.k_norm.register_forward_hook(collect)
        for b in bs:
            b.x=b.forward(m,b.x)
            if i>=29:
                a=F.one_hot(b.cls,3).float()*b.mask[...,None]
                hs.append(a.flatten(0,1).T@b.x.flatten(0,1).float())
        if i in attn:
            handle.remove()
            assert len(sums)==len(bs)
            muK[i]=(sum(sums)/sum(b.mask.sum() for b in bs)).to(dt)
        if i>=29:
            muJ[i]=sum(hs)/sum(torch.bincount(b.cls[b.mask],minlength=3) for b in bs)[:,None]
        if i%12==11:log('cal',i)
    assert torch.isfinite(muJ[59]).all()
def install(m,i,mode,g):
    if mode=='K':
        def cut(mod,args,y):
            z=y.clone()
            z[:,:,g,:]=muK[i][g]
            return z
        return m.self_attn.k_norm.register_forward_hook(cut)
    assert mode=='O'
    def off(mod,args):
        h=args[0]
        z=h.clone().reshape(*h.shape[:2],4,6,256)
        z[:,:,g,:,:]=0
        return (z.reshape_as(h),)
    return m.self_attn.o_proj.register_forward_pre_hook(off)
def jsetup():
    global J,valid
    path=hf_hub_download('neuronpedia/jacobian-lens','qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt',revision=lensrev,local_files_only=True)
    J=torch.load(path,map_location='cpu',weights_only=True,mmap=True)['J']
    special=set(tok.all_special_ids)|set(tok.added_tokens_decoder.keys())
    valid=torch.zeros(W.shape[0],dtype=torch.bool)
    for i,s in enumerate(tok.batch_decode([[i] for i in range(len(tok))])):
        if i not in special and s.strip() and '�' not in s:valid[i]=True
    valid=valid.to(device)
def jcut(h,b,A,i):
    x=h[b.mask].float()
    c=b.cls[b.mask]
    pieces=[]
    for a in range(0,len(x),512):
        xx=x[a:a+512]
        v=unembed(xx@A.T)
        v[:,~valid]=-torch.inf
        v.scatter_(1,b.skip[a:a+512],-torch.inf)
        pieces.append(v.topk(10).indices)
        del v
    ids=torch.cat(pieces)
    u,inv=torch.unique(ids,return_inverse=True)
    atoms=F.normalize((W[u].float()*gain)@A,dim=-1)
    r=x-muJ[i][c]
    out=[]
    for s in range(0,len(r),128):
        V=atoms[inv[s:s+128]]
        G=V@V.transpose(1,2)
        rhs=V@r[s:s+128,:,None]
        coeff=torch.linalg.solve_ex(G+torch.eye(10,device=device)*1e-6,rhs)[0]
        out.append((V.transpose(1,2)@coeff)[...,0])
    h[b.mask]=h[b.mask]-torch.cat(out).to(dt)
    return h
