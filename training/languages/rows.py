"""rows.py: gen/*.jsonl + sentences/*.txt + English rows -> prep/{train,dev}.jsonl. Each row: units (words; characters in Chinese and Japanese) marked keep 1 / delete 0"""
import json,random,re,collections,os,sys
from languages import LANG,JOINED,TWICE,CLOCK
random.seed(5)
CJK="\u3001-\u9fff\uff00-\uffff"
UNIT=re.compile(f"[{CJK}]|[^\\s{CJK}]+")               # as src/clean.c splits text
def units(t,l=None): return UNIT.findall(t)
C=lambda l:{"ar":"،","zh":"，","ja":"、"}.get(l,",")
END=lambda l:"。" if l in JOINED else "."
low=lambda s:s[:1].lower()+s[1:] if s[1:2].islower() or len(s)==1 else s
up=lambda s:s[:1].upper()+s[1:]
STOP=re.compile(r"[,.;:!?，。、；：！？،؛؟…]+$")
class Row:
    """pieces of text, each kept or not"""
    def __init__(s,l): s.l=l;s.w=[];s.y=[]
    def add(s,t,y):
        for u in units(t,s.l): s.w.append(u);s.y.append(y)
        return s
def pause(l): return C(l) if random.random()<.8 else random.choice(["","...",END(l)]) 
def filler(l,soft=.25):
    _,um,so,_,_=LANG[l];return random.choice(so) if random.random()<soft else random.choice(um)
def twice(t,l):
    """"very" -> "very, very", meant"""
    if l in JOINED:
        k=[w for w in TWICE[l] if w in t];w=random.choice(k) if k else "";return t.replace(w,w+random.choice(["",C(l)])+w,1) if k else None
    U=units(t,l);k=[i for i,u in enumerate(U) if u.lower() in TWICE[l]]
    if not k: return None
    i=random.choice(k);U[i:i+1]=[U[i]+random.choice([",",",",""]).replace(",",C(l)),low(U[i])];return " ".join(U)
def cue(l):
    c=random.choice(LANG[l][3]);r=random.random();p=pause(l)
    if r<.25: c=filler(l,.1)+C(l)*(random.random()<.6)+("" if l in JOINED else " ")+c
    elif r<.33: c=c+C(l)+("" if l in JOINED else " ")+filler(l,.1)
    return up(c)+p if random.random()<.08 else c+p
def swap(t,l):
    """{wrong|right} -> a self-correction, or both meant"""
    m=re.search(r"\{([^{}|]+)\|([^{}|]+)\}",t)
    if not m or t.count("{")!=1: return None
    A,B=m[1].strip(),m[2].strip();pre,post=t[:m.start()],t[m.end():]
    if A.lower()==B.lower() or len(A)>60 or not A or not B: return None
    if l not in JOINED and ((pre and pre[-1] not in " ¿¡«(\"„“") or (post and post[0].isalnum())): return None
    if STOP.search(A): return None
    R=Row(l);r=random.random();gap="" if l in JOINED else " "
    if r<.13:                                              # both meant: nothing goes
        return R.add(pre+random.choice(LANG[l][4]+["{A}"+C(l)+gap+"{B}"]).format(A=A,B=B)+post,1)
    if r<.20: return R.add(pre+B+post,1)
    P=units(pre,l);start=0                                  # the last clause before the phrase
    for i,u in enumerate(P):
        if STOP.search(u): start=i+1
    lead=P[start:]
    mode=random.random()
    if mode<.50 or not lead:                               # only the phrase is said again
        R.add(pre,1).add(A+(pause(l) if random.random()<.75 else ""),0)
        if random.random()<(.93 if l not in JOINED else .97): R.add(cue(l),0)
        R.add(B+post,1)
    elif mode<.78:                                         # some words before it too
        k=random.randint(1,min(len(lead),3 if l not in JOINED else 6));j=gap.join(lead[-k:])
        R.add(gap.join(P[:len(P)-k]),1).add(j+gap+A+pause(l),0)
        if random.random()<.85: R.add(cue(l),0)
        R.add(j+gap+B+post,1)
    else:                                                  # the whole clause, sometimes said to its end
        j=gap.join(lead);tail=post if random.random()<.4 and len(units(post,l))<9 and not STOP.search(post[:-1] or "x") else ""
        R.add(gap.join(P[:start]),1).add(j+gap+A+(STOP.sub("",tail)+random.choice([C(l),END(l)]) if tail.strip() else pause(l)),0).add(cue(l),0)
        R.add(j+gap+B+post,1)
    if len(R.w)>8 and random.random()<.25: hesitate(R,1)
    return R
def hesitate(R,n):
    """fillers, stutters and restarts in a row of its own"""
    l=R.l
    for _ in range(n):
        L=len(R.w);i=random.randrange(L+1) if random.random()<.75 else 0;r=random.random()
        inside=0<i<L and R.y[i-1]==0 and R.y[i]==0
        if r<.62 or l in JOINED and r<.75:
            f=filler(l,.2);real=f in LANG[l][2];f=units(f,l);p=C(l) if real else random.choice([C(l),C(l),"","..." if random.random()<.2 else C(l)])
            if p: f=f+[p] if l in JOINED else f[:-1]+[f[-1]+p]
            if i==0 and l not in JOINED: f[0]=up(f[0])
            if i and i<L and R.w[i-1][-1].isalnum() and (real or random.random()<.45) and l not in JOINED and R.y[i-1]: R.w[i-1]+=C(l)
            R.w[i:i]=f;R.y[i:i]=[0]*len(f)
        elif i<L and R.y[i]:                               # says one to four words twice, or stops in the middle of one
            k=random.randint(1,3) if l not in JOINED else random.randint(2,6)
            if not all(R.y[i:i+k]) or any(STOP.search(u) for u in R.w[i:i+k]) or i+k>L: continue
            c=list(R.w[i:i+k])
            if any(u.lower() in TWICE[l] for u in c) and k<3 or k<3 and "".join(c) in TWICE[l]: continue
            if r>.93 and l not in JOINED and len(c[-1])>4 and c[-1].isalpha(): c[-1]=c[-1][:random.randint(2,len(c[-1])-2)]+random.choice(["-",""])
            q=random.choice([C(l),C(l),"","..."])
            if random.random()<.25: q=C(l);c=c+[q]+units(filler(l,0),l)+[C(l)] if l in JOINED else c[:-1]+[c[-1]+q]+[filler(l,0)+C(l)]
            elif q: c=c+[q] if l in JOINED else c[:-1]+[c[-1]+q]
            m=random.choice([1,1,1,1,2,2,3])
            if m>1 and random.random()<.5: c=c*(m-1)+[u for u in(x.rstrip(",，、،") for x in c) if u]     # "I want, I want I want"
            else: c=c*m
            R.w[i:i]=c;R.y[i:i]=[0]*len(c)
    return R
TIME=re.compile(r"^(\d{1,2})[:.h](\d\d)(\D*)$")
def clock(w,l):
    """10:30 -> 10 30, as the speech model sometimes writes a time; all of it meant"""
    k=[i for i,u in enumerate(w) if TIME.match(u)]
    if not k: return None
    R=Row(l);R.w=list(w);R.y=[1]*len(w);
    for i in reversed(k): h,m,e=TIME.match(R.w[i]).groups();R.w[i:i+1]=[h,m+e];R.y.append(1)
    return R
SAY="one two three four five six seven eight nine ten eleven twelve".split();MIN="zero zero|fifteen|thirty|forty five|oh five|ten|twenty|30|45|15|00|10|20|05|50".split("|")
def spoken_clock(w):
    """a time in an English sentence becomes another one, in figures or words"""
    k=[i for i,u in enumerate(w) if TIME.match(u)]
    if not k: return None
    w=list(w);i=random.choice(k);m=random.choice(MIN);h=random.randrange(12);e=TIME.match(w[i])[3];w[i:i+1]=[str(h+1) if m[0].isdigit() else SAY[h]]+(m+e).split();R=Row("en");R.w=w;R.y=[1]*len(w);return R
def row(R,src): return dict(w=R.w,y=R.y,src=src,l=R.l)
def main():
    out={"train":[],"dev":[]};st=collections.Counter()
    for l in LANG:
        if l=="en": continue
        G=[json.loads(x) for x in open(f"gen/{l}.jsonl")];seen=set();cues=[c for c in LANG[l][3] if len(c)>(2 if l in JOINED else 4)]
        strong=re.compile(r"[,.，。、،]\s*("+"|".join(map(re.escape,sorted(cues,key=len,reverse=True)))+r")\s*[,.，。、،]",re.I);ums={u for u in LANG[l][1]}
        items=[]
        for g in G:
            t=g["t"].strip().strip('"„“”«»');k=g["kind"]
            if t in seen or len(t)<4 or "[" in t or len(units(t,l))>120: st[l,"dup or odd"]+=1;continue
            seen.add(t)
            if k!="swap":
                if "{" in t or any(STOP.sub("",u).lower() in ums for u in units(t,l)) or (k in("keep","plain") and strong.search(t)): st[l,"not clean"]+=1;continue
            elif not re.search(r"\{[^{}|]+\|[^{}|]+\}",t): k="plain"
            items.append((k,t))
        random.shuffle(items);cut=max(60,len(items)//12)
        for i,(k,t) in enumerate(items):
            s="dev" if i<cut else "train"
            for _ in range(1 if s=="dev" else 4 if k=="swap" else 1):
                if k=="swap":
                    R=swap(t,l)
                    if not R: st[l,"swap unusable"]+=1;break
                else: R=Row(l).add(t,1)
                out[s].append(row(R,"fix" if k=="swap" and 0 in R.y else "clean"));st[l,s]+=1
            if k in("plain","keep","swap") and k!="late" and "{" not in t:
                for _ in range(2 if s=="train" else random.random()<.4): R=hesitate(Row(l).add(t,1),random.choice([1,1,2,3]));out[s].append(row(R,"um" if 0 in R.y else "clean"))
        S=[x.strip() for x in open(f"sentences/{l}.txt")];S=[x for x in S if 2<len(units(x,l))<45 and not re.search(r"[<>\[\]{}|]",x)];random.shuffle(S)
        for i,t in enumerate(S[:5200]):
            s="dev" if i<100 else "train"
            if i%5<3 and i>=50: R=hesitate(Row(l).add(t,1),random.choice([1,1,2,2,3]));out[s].append(row(R,"read um" if 0 in R.y else "read"))
            else: out[s].append(row(Row(l).add(t,1),"read"))
            st[l,"read "+s]+=1
        D=[d for d in(twice(t,l) for t in S[5200:]+S[:5200]+[t for k,t in items if "{" not in t]) if d][:420]
        for i,t in enumerate(D): out["dev" if i<20 else "train"].append(row(Row(l).add(t,1),"twice"))
        st[l,"twice"]=len(D)
    for s in out:
        en=[json.loads(x) for x in open(f"english/{s}.jsonl")];[r.update(l="en") for r in en]
        for r in [r for r in en if 0 not in r["y"]]:
            for _ in range(2):
                R=spoken_clock(r["w"])
                if R: en.append(row(R,"clock"))
        for r in [r for r in out[s] if 0 not in r["y"]]:
            R=clock(r["w"],r["l"])
            if R: out[s].append(row(R,"clock"))
        for l in CLOCK:
            for _ in range((400 if l=="en" else 80) if s=="train" else 4):
                R=Row(l).add(re.sub(r"\{T\}",lambda m:f"{random.randrange(1,13 if l=='en' else 24)} {random.randrange(0,60,5):02}",random.choice(CLOCK[l].split("|"))),1);out[s].append(row(R if random.random()<.6 else hesitate(R,1),"clock"))
        out[s]+=en;print("clock",collections.Counter(r["l"] for r in out[s] if r["src"]=="clock"))
        random.shuffle(out[s]);os.makedirs("prep",exist_ok=True);open(f"prep/{s}.jsonl","w").writelines(json.dumps(r,ensure_ascii=False)+"\n" for r in out[s]);print(s,len(out[s]),collections.Counter(r["l"] for r in out[s]))
    for k,v in sorted(st.items()): print(k,v,end="; ")
    if "-v" in sys.argv:
        for l in LANG:
            print("\n==",l)
            for r in random.sample([r for r in out["train"] if r["l"]==l and 0 in r["y"]],5): print("  ",("" if l in JOINED else " ").join(w if y else f"[{w}]" for w,y in zip(r["w"],r["y"]))[:230])
if __name__=="__main__": main()
