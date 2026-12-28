"""export.py <run dir> <out.bin> [threshold]: trained tagger -> the file dictation-clean reads (int8, one scale per row)"""
import sys,struct,torch,numpy as np
from transformers import AutoModel
m,o=sys.argv[1:3];n=AutoModel.from_pretrained(m,add_pooling_layer=False);c=n.config;s=n.state_dict()
import os
h=torch.load(m+"/head.pt",map_location="cpu") if os.path.exists(m+"/head.pt") else {"weight":torch.ones(1,c.hidden_size)*.1,"bias":torch.zeros(1)}
V=open(m+"/vocab.txt",encoding="utf-8").read().split("\n")[:-1];b="".join(w+"\0" for w in V).encode();pos=256
f=open(o,"wb");f.write(struct.pack("<8if",0x324c4344,len(V),c.hidden_size,c.num_hidden_layers,c.num_attention_heads,c.intermediate_size,pos,len(b),float(sys.argv[3]) if len(sys.argv)>3 else .5));f.write(b+b"\0"*(-len(b)%4))
vec=lambda x:f.write(x.detach().float().cpu().numpy().astype("<f4").tobytes())
def mat(x):
    x=x.detach().float().cpu().numpy();k=np.abs(x).max(1)/127+1e-12;vec(torch.tensor(k));q=np.round(x/k[:,None]).astype("int8").tobytes();f.write(q+b"\0"*(-len(q)%4))
def lin(p): mat(s[p+".weight"]);vec(s[p+".bias"])
def norm(p): vec(s[p+".weight"]);vec(s[p+".bias"])
mat(s["embeddings.word_embeddings.weight"]);mat(s["embeddings.position_embeddings.weight"][:pos]+s["embeddings.token_type_embeddings.weight"][0]);norm("embeddings.LayerNorm")
for l in range(c.num_hidden_layers):
    p=f"encoder.layer.{l}."
    for q in("attention.self.query","attention.self.key","attention.self.value","attention.output.dense"): lin(p+q)
    norm(p+"attention.output.LayerNorm");lin(p+"intermediate.dense");lin(p+"output.dense");norm(p+"output.LayerNorm")
mat(h["weight"]);vec(h["bias"]);f.close();print(o,os.path.getsize(o)//1000,"KB")
