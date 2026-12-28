"""The word pieces src/clean.c makes: the longest piece that fits, again and again. "##" marks a piece inside a word."""
class Pieces:
    def __init__(s,file): s.id={w:i for i,w in enumerate(open(file,encoding="utf-8").read().split("\n")[:-1])};s.long=max(map(len,s.id));s.unk,s.cls,s.sep=100,101,102
    def __call__(s,word):
        o=[];i=0
        while i<len(word):
            for j in range(min(len(word),i+s.long),i,-1):
                p=word[i:j];k=s.id.get("##"+p) if i else s.id.get(p,s.id.get("##"+p))
                if k is not None: break
            else: j,k=i+1,s.unk
            o.append(k);i=j
        return o
