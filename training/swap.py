"""swap.py <published BF16 gguf> <original safetensors> [<tuned safetensors> <out gguf>]: replaces weights inside a GGUF, pairing tensors by exact content"""
import sys,shutil,hashlib,numpy as np,torch
from gguf import GGUFReader
from safetensors.torch import load_file
g,o=sys.argv[1:3];R=GGUFReader(g);S=load_file(o)
def forms(t):
    """the ways a converter may have stored a tensor"""
    t=t.contiguous();yield "same",t
    if t.ndim==2: yield "T",t.T.contiguous()
    if t.ndim==3: yield "sq",t.squeeze()
def enc(t,ty):
    if ty=="BF16": return t.to(torch.bfloat16).reshape(-1).view(torch.int16).numpy().tobytes()
    if ty=="F16": return t.float().numpy().astype("<f2").tobytes()
    if ty=="F32": return t.float().numpy().astype("<f4").tobytes()
H={}
for k,t in S.items():
    for f,x in forms(t):
        for ty in("BF16","F16","F32"): H.setdefault((ty,hashlib.sha1(enc(x,ty)).digest()),(k,f))
M={};un=[]
for t in R.tensors:
    ty=t.tensor_type.name;h=H.get((ty,hashlib.sha1(t.data.tobytes()).digest()));M[t.name]=h
    if not h: un.append((t.name,ty,list(map(int,t.shape))))
used={h[0] for h in M.values() if h};print("gguf tensors",len(M),"paired",sum(map(bool,M.values())),"| not in gguf:",[k for k in S if k not in used][:12],len(set(S)-used));print("unpaired:",un[:20],len(un))
if len(sys.argv)>4:
    N={(k if k in S else k.removeprefix("model.")):t for k,t in load_file(sys.argv[3]).items()};shutil.copy(g,sys.argv[4]);W=GGUFReader(sys.argv[4],"r+");c=0
    for t in W.tensors:
        if M[t.name]:
            k,f=M[t.name];b=enc(dict(forms(N[k]))[f],t.tensor_type.name);v=np.frombuffer(b,dtype=t.data.dtype).reshape(t.data.shape);c+=not np.array_equal(v,t.data);t.data[...]=v
    W.data.flush();print("tensors changed:",c,"of",sum(map(bool,M.values())));assert c>300 and sum(map(bool,M.values()))==len(M)-2
