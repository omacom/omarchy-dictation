"""label.py <weights>: what the model writes for the clean recordings, so training can hold it to that -> prep/keep.jsonl"""
import sys, glob, json, random, zlib, numpy as np
from concurrent.futures import ThreadPoolExecutor
from model import load, write
P, M = load(sys.argv[1]); random.seed(7); R = []
for f in sorted(glob.glob("prep/y-??.jsonl")) + ["prep/fleurs.jsonl", "prep/ls.jsonl"]:
    r = [json.loads(x) | dict(k=f[5:-6]) for x in open(f)]; R += random.sample(r, min(len(r), 22000)) if "/ls." in f else r
A = {k: np.memmap(f"prep/{k}.i16", "int16", "r") for k in {r["k"] for r in R}}; R.sort(key=lambda r: -r["n"]); B = []; i = good = 0
while i < len(R): n = min(96, max(16, int(700 * 16000 / R[i]["n"]))); B.append(R[i:i + n]); i += n
get = lambda b: [A[r["k"]][r["at"]:r["at"] + r["n"]].astype("f4") / 32768 for r in b]
with ThreadPoolExecutor(4) as x, open("prep/keep.jsonl", "w") as out:
    q = [x.submit(get, b) for b in B[:6]]
    for i, b in enumerate(B):
        if i + 6 < len(B): q.append(x.submit(get, B[i + 6]))
        for r, t in zip(b, write(P, M, q.pop(0).result())):
            t = t.strip(); e = t.encode(); s = r["n"] / 16000       # no recordings it wrote too little, too much or the same over and over for
            if len(t) > 5 and (1 if r["l"] in ("zh", "ja", "ko") else 5) < len(t) / s < 28 and len(e) / len(zlib.compress(e)) < 2: out.write(json.dumps(r | dict(t=t), ensure_ascii=False) + "\n"); good += 1
print("KEPT", good, "of", len(R))
