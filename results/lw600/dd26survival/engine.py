"""CPU fallback in a separate Colab VM. BF16 weights, FP32 dense multiplies with output rounded to BF16."""
from pathlib import Path
import torch,os,sys,json,time,hashlib
p=Path('model_dd.py').read_text()
p=p.replace("device='cuda'","device='cpu'").replace('torch.cuda.is_bf16_supported() and ','').replace('torch.set_num_threads(2)','torch.set_num_threads(8)').replace('torch.cuda.get_device_properties(0).total_memory/(2**30)','48').replace('torch.cuda.get_device_name()',"'Colab CPU float32 matmul'").replace('torch.cuda.synchronize()','pass').replace('torch.cuda.max_memory_allocated()','0')
raw_linear=torch.nn.functional.linear
def linear(x,w,bias=None):
    if w.dtype==torch.bfloat16:
        return raw_linear(x.float(),w.float(),bias.float() if bias is not None else None).bfloat16()
    return raw_linear(x,w,bias)
torch.nn.functional.linear=linear
raw_sdpa=torch.nn.functional.scaled_dot_product_attention
def sdpa(q,k,v,*args,**kwargs):
    return raw_sdpa(q.float(),k.float(),v.float(),*args,**kwargs).to(q.dtype)
torch.nn.functional.scaled_dot_product_attention=sdpa
if torch.cuda.is_available():
    p=Path("model_dd.py").read_text()
    torch.nn.functional.linear=raw_linear
    torch.nn.functional.scaled_dot_product_attention=raw_sdpa
ns={}
exec(p,ns)
globals().update(ns)

def put(x,path):
    torch.save(x,path+'.tmp')
    os.replace(path+'.tmp',path)
def get(path):return torch.load(path,weights_only=True,map_location=device)
def write(d,path):
    Path(path+'.tmp').write_text(json.dumps(d,allow_nan=False))
    os.replace(path+'.tmp',path)
def flatten(bs):return [x for b in bs for x in b.rows]
def pack():
    # Keep all four alternatives in a batch, and preserve their order.
    groups=[sets[i:i+4] for i in range(0,len(sets),4)]
    groups.sort(key=lambda g:len(g[0]['ids']))
    return [Batch([x for g in groups[j:j+12] for x in g]) for j in range(0,len(groups),12)]
def faster():
    if device=='cpu':
        dense=W.float()
        def fast(x):return F.linear(norm(x.to(dt)).float(),dense).to(dt).float()
        ns['unembed']=fast
    return ns['unembed']
