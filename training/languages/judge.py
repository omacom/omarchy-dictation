"""judge.py <run dir>: held-out rows, the hand-written test, clean speech (FLEURS) and the English exam, by the trained model itself"""
import sys,json,re,collections,os
m=sys.argv[1];sys.argv=["x",m,"x","1","64","1"];src=open(os.path.dirname(os.path.abspath(__file__))+"/train.py").read().split('if __name__=="__main__"')[0];exec(src)
from rows import units
net=Net(m).to(D).eval();net.out.load_state_dict(torch.load(m+"/head.pt"))
TH=float(os.environ.get("TH",.5))
def keep(W):
    R=[dict(w=w,y=[1]*len(w),l="x") for w in W];out=[None]*len(R);ix=sorted(range(len(R)),key=lambda i:len(R[i]["w"]))
    with torch.no_grad(),amp():
        for a in range(0,len(ix),64):
            b=ix[a:a+64];i,k,f,t=batch([R[j] for j in b],False);p=torch.sigmoid(net(i,k,f).float()).tolist()
            for j,q in zip(b,p): out[j]=[v>=TH for v in q[:len(R[j]["w"])]]
    return out
def norm(s,l):
    import unicodedata
    s=''.join(c if unicodedata.category(c)[0] in 'LNM' else ' ' for c in unicodedata.normalize('NFKC',s).lower());return list(s.replace(' ','')) if l in('zh','ja') else s.split()
def dist(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1): q.append(min(p[j]+1,q[-1]+1,p[j-1]+(x!=y)))
        p=q
    return p[-1]
print("held-out:");S=evaluate(net,[json.loads(x) for x in open("prep/dev.jsonl")]);net.eval()
T=[];l=""
for x in open(os.path.dirname(os.path.abspath(__file__))+"/spoken.txt"):
    x=x.rstrip()
    if x[0]=="#": l=x[2:];continue
    w,y=[],[];on=1
    for part in re.split(r"([\[\]])",x):
        if part=="[": on=0
        elif part=="]": on=1
        else: u=units(part);w+=u;y+=[on]*len(u)
    T.append((l,w,y))
G=keep([w for _,w,_ in T]);H=collections.defaultdict(lambda:[0,0,0,0,0,0]);bad=[]
hard=lambda w:re.search(r"\w",w)
for (l,w,y),g in zip(T,G):
    mess=0 in y;h=H[l];same=lambda z:[re.sub(r"\W","",u).lower() for u,a in zip(w,z) if a and hard(u)];ok=same(g)==same(y);h[0 if mess else 2]+=ok;h[1 if mess else 3]+=1
    if not ok: h[4]+=sum(b and not a and bool(hard(u)) for a,b,u in zip(g,y,w));h[5]+=sum(a and not b and bool(hard(u)) for a,b,u in zip(g,y,w))
    if not ok: bad.append((l,("" if l in JOINED else " ").join(u if a else f"[{u}]" for u,a in zip(w,g))))
F={}
for l in LANG:
    r=json.load(open(f"fleurs/{l}/ref.json"));h=json.load(open(f"fleurs/{l}/raw--.json"));k=[q for q in r if h.get(q)];W=[units(h[q]) for q in k];g=keep(W);a=b=n0=gone=0
    for q,w,v in zip(k,W,g):
        R=norm(r[q],l);a+=dist(R,norm(h[q],l));c=("" if l in JOINED else " ").join(u for u,z in zip(w,v) if z);b+=dist(R,norm(c,l));n0+=len(R);gone+=sum(not z and bool(hard(u)) for u,z in zip(w,v))
        if gone and "-v" in os.environ.get("SHOW","") and not all(v): print("  harm",l,("" if l in JOINED else " ").join(u if z else f"[{u}]" for u,z in zip(w,v))[:200])
    F[l]=(100*a/n0,100*b/n0,gone)
pc=lambda s:f"{100*s[1]/s[0]:.0f}% -{s[2]} +{s[3]}" if s else "-"
print("lang | held-out messy | held-out clean | by hand messy, clean (lost, left) | FLEURS before -> after, words removed")
for l in LANG: h=H.get(l);print(l,"|",pc(S.get(l+" messy")),"|",pc(S.get(l+" clean")),"|",f"{h[0]}/{h[1]} {h[2]}/{h[3]} -{h[4]} +{h[5]}" if h else "-","|","%.2f -> %.2f, %d"%F[l])
if os.environ.get("SHOW"): [print("  ",*b) for b in bad]
