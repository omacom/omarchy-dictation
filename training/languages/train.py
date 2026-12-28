"""train.py <base> <out> [epochs] [batch] [lr] [--teach soft.jsonl]: marks each word keep/delete, in any of the languages"""
import sys,json,random,re,time,os,math
import torch,torch.nn as nn,shutil
from transformers import AutoModel,get_linear_schedule_with_warmup as sched
from languages import LANG,JOINED
from pieces import Pieces
M,O=sys.argv[1:3];EP,B,LR=int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]);T=sys.argv[sys.argv.index("--teach")+1] if "--teach" in sys.argv else None
random.seed(1);torch.manual_seed(1);D="cuda";torch.backends.cuda.matmul.allow_tf32=True
class Net(nn.Module):
    def __init__(s,m):
        super().__init__();s.enc=AutoModel.from_pretrained(m,dtype=torch.float32,add_pooling_layer=False);s.drop=nn.Dropout(.1);s.out=nn.Linear(s.enc.config.hidden_size,1)
    def forward(s,ids,mask,first): h=s.enc(input_ids=ids,attention_mask=mask).last_hidden_state;return s.out(s.drop(h)).squeeze(-1).gather(1,first)
tok=Pieces(M+"/vocab.txt")
n=lambda w:re.sub(r"[^\w$%'\u0300-\u036f\u064b-\u0655]","",w)
POOL={}
def aug(r):
    w,y,l=list(r["w"]),list(r["y"]),r["l"];joined=l in JOINED
    if POOL and len(w)<60 and random.random()<.35:            # paragraphs: several dictations in a row
        for _ in range(random.randint(1,4)):
            o=random.choice(POOL[l])
            if len(w)+len(o['w'])>130: break
            w+=o['w'];y+=o['y']
    if random.random()<.12 and not joined:                                   # extra hesitations and stutters, as real speech has
        for _ in range(random.randint(1,2)):
            i=random.randrange(len(w))
            if random.random()<.6: f=[random.choice(LANG[l][1])];c=random.choice([",",""]);w[i:i]=[q+c for q in f];y[i:i]=[0]*len(f)
            elif n(w[i]) and not w[i][0].isdigit(): w.insert(i,n(w[i])+random.choice([",",""]));y.insert(i,0)
    q=random.random()
    if l=="zh" and random.random()<.65: w=[x.replace("，",",") for x in w]   # the speech model writes plain commas in Chinese
    if joined:                                                 # as much without commas and full stops
        if q<.35: k=[i for i,x in enumerate(w) if x not in ("，。、," if q<.2 else "，、,")];w,y=[w[i] for i in k],[y[i] for i in k]
    elif q<.25: w=[n(x).lower() or x for x in w]                  # no punctuation or capitals
    elif q<.45: w=[x.rstrip(",،") or x for x in w]               # recognizers often leave commas out
    return (w,y) if w else (r['w'],r['y'])
def batch(rs,train):
    W=[aug(r) if train else (r["w"],r["y"]) for r in rs] if "p" not in rs[0] else [(r["w"],r["p"]) for r in rs]
    L=max(len(w) for w,_ in W);I=[];f=torch.zeros(len(W),L,dtype=torch.long);t=torch.full((len(W),L),-1.)
    for i,(w,y) in enumerate(W):
        I.append([tok.cls])
        for k,u in enumerate(w):
            p=tok(u)
            if len(I[i])+len(p)>255: break
            f[i,k]=len(I[i]);t[i,k]=y[k];I[i]+=p
        I[i].append(tok.sep)
    P=max(map(len,I));ids=torch.tensor([q+[0]*(P-len(q)) for q in I]);m=torch.tensor([[1]*len(q)+[0]*(P-len(q)) for q in I])
    return tuple(x.to(D,non_blocking=True) for x in(ids,m,f,t))
def batches(rs,train):
    ix=sorted(range(len(rs)),key=lambda i:len(rs[i]["w"])+random.random()*4*train);g=[ix[i:i+B] for i in range(0,len(ix),B)]
    if train: random.shuffle(g)
    return [[rs[i] for i in q] for q in g]
amp=lambda:torch.autocast("cuda",torch.bfloat16,enabled="deberta" not in M)
def evaluate(net,rs):
    net.eval();S={}
    with torch.no_grad(),amp():
        for b in batches(rs,False):
            i,m,f,t=batch(b,False);p=torch.sigmoid(net(i,m,f).float())
            for r,q,y in zip(b,p.tolist(),t.tolist()):
                k=len(r["w"]);g=[int(a>=.5) for a in q[:k]];w=[int(v) for v in y[:k]];s=S.setdefault(r["l"]+(" messy" if 0 in w else " clean"),[0,0,0,0]);s[0]+=1;s[1]+=g==w;s[2]+=sum(a<b for a,b in zip(g,w));s[3]+=sum(a>b for a,b in zip(g,w))
    net.train();return S
if __name__=="__main__":
    rd=lambda f:[json.loads(l) for l in open(f)]
    tr,dv=rd("prep/train.jsonl"),rd("prep/dev.jsonl");net=Net(M).to(D);[POOL.setdefault(r["l"],[]).append(r) for r in tr];soft=rd(T) if T else []
    print(M,sum(p.numel() for p in net.parameters())/1e6,"M params, rows",len(tr),"+",len(soft),flush=True)
    mix=lambda:batches(tr,True)+(batches(soft,False) if soft else [])
    steps=EP*len(mix());opt=torch.optim.AdamW(net.parameters(),lr=LR,weight_decay=.01);sc=sched(opt,steps//12,steps);best=0
    for e in range(EP):
        t0=time.time();g=mix();random.shuffle(g);tot=0
        for b in g:
            i,m,f,t=batch(b,True);k=t>=0
            with amp(): z=net(i,m,f)
            l=nn.functional.binary_cross_entropy_with_logits(z.float()[k],t[k],weight=torch.where(t[k]>.5,1.5,1.));l.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();sc.step();opt.zero_grad();tot+=l.item()
        S=evaluate(net,dv);ex=sum(s[1] for s in S.values())/sum(s[0] for s in S.values())
        print(f"epoch {e+1} loss {tot/len(g):.4f} {time.time()-t0:.0f}s exact {100*ex:.1f}% |"," | ".join(f"{k} {100*s[1]/s[0]:.0f}% -{s[2]} +{s[3]}" for k,s in sorted(S.items())),flush=True)
        if ex>best: best=ex;os.makedirs(O,exist_ok=True);net.enc.save_pretrained(O);shutil.copy(M+"/vocab.txt",O);torch.save(net.out.state_dict(),O+"/head.pt")
