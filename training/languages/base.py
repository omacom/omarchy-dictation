"""base.py <pieces>: XLM-RoBERTa base with only the word pieces our languages use -> runs/base"""
import sys,json,glob,collections,unicodedata,os,shutil,torch,sentencepiece
from safetensors.torch import load_file,save_file
from languages import JOINED
from rows import units
SRC=sys.argv[2] if len(sys.argv)>2 else "xlmr";O=sys.argv[3] if len(sys.argv)>3 else "runs/base"
sp=sentencepiece.SentencePieceProcessor(SRC+"/sentencepiece.bpe.model");V={}                       # our spelling -> XLM-R's row
for i in range(3,sp.get_piece_size()):
    p=sp.id_to_piece(i)
    if p.startswith("▁"):
        if len(p)>1: V[p[1:]]=i+1
    else:
        V["##"+p]=i+1
        if len(p)==1 and ("぀"<=p<="ヿ" or "㐀"<=p<="鿿"): V.setdefault(p,i+1)     # Chinese and Japanese characters each start a word
text=[]                                                    # (language, unit, times)
for f in glob.glob("sentences/*.txt"):
    l=f.split("/")[-1][:2];text+=[(u) for t in open(f) for u in units(t,l)]
for f in glob.glob("prep/train.jsonl"): text+=[u for t in open(f) for u in json.loads(t)["w"]]
text=collections.Counter(text)
for c in {c for u in text for c in u}:                     # full-width commas and the like are plain ones to XLM-R
    q=unicodedata.normalize("NFKC",c)
    for a in("","##"):
        if a+c not in V and "##"+c not in V and (a+q in V or "##"+q in V): V[a+c]=V.get(a+q,V.get("##"+q))
long=max(map(len,V));use=collections.Counter();miss=collections.Counter()
for u,n in text.items():
    i=0
    while i<len(u):
        for j in range(min(len(u),i+long),i,-1):
            p=u[i:j];k=("##"+p if "##"+p in V else None) if i else (p if p in V else "##"+p if "##"+p in V else None)
            if k: use[k]+=n;break
        else: j=i+1;miss[u[i]]+=n
        i=j
ok=lambda c:c.isascii() or unicodedata.category(c)[0]!="L" or any(s in unicodedata.name(c,"") for s in("LATIN","GREEK","ARABIC","HANGUL SYLLABLE","CJK UNIFIED","HIRAGANA","KATAKANA"))
one=[k for k in V if len(k.removeprefix("##"))==1 and ok(k[-1])]
keep=list(dict.fromkeys(one+[k for k,n in use.most_common() if n>1]))[:int(sys.argv[1])-103]
words=[f"[unused{i}]" for i in range(100)]+["[UNK]","[CLS]","[SEP]"]+keep;row=[1]*100+[3,0,2]+[V[k] for k in keep]
S=load_file(SRC+"/model.safetensors");S={k.removeprefix("roberta."):v for k,v in S.items()};c=json.load(open(SRC+"/config.json"))
S={k:v for k,v in S.items() if k.startswith(("embeddings","encoder")) and "position_ids" not in k}
S["embeddings.word_embeddings.weight"]=S["embeddings.word_embeddings.weight"][row].clone();S["embeddings.position_embeddings.weight"]=S["embeddings.position_embeddings.weight"][2:258].clone()   # XLM-R counts positions from 2
c.update(model_type="bert",architectures=["BertModel"],vocab_size=len(words),max_position_embeddings=256,type_vocab_size=1,pad_token_id=0);c={k:v for k,v in c.items() if k not in("bos_token_id","eos_token_id")}
os.makedirs(O,exist_ok=True);save_file({k:v.contiguous() for k,v in S.items()},O+"/model.safetensors",metadata={"format":"pt"});json.dump(c,open(O+"/config.json","w"),indent=1)
open(O+"/vocab.txt","w").write("".join(w+"\n" for w in words));print("pieces used",len(use),"kept",len(words),"single",len(one),"seen but unknown",miss.most_common(12),"used but cut",sum(n for k,n in use.items() if k not in set(keep))/sum(use.values()))
