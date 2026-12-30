"""yodas.py <language>=<files>...: streams everyday speech (YODAS, CC BY) -> prep/y-<language>.i16 and .jsonl, neighbouring phrases joined into 3 to 18 seconds"""
import sys, io, json, random, tarfile, wave, subprocess, os, numpy as np
from concurrent.futures import ProcessPoolExecutor
U = "https://huggingface.co/datasets/espnet/yodas1.1/resolve/main/data"
def one(job):
    l, i = job; g = random.Random(f"{l}{i}"); out = f"prep/y-{l}-{i}"; at = 0; A = open(out + ".i16", "wb"); J = open(out + ".jsonl", "w")
    p = subprocess.Popen(["curl", "-sfL", "--retry", "3", f"{U}/{l}000/audio/{i:08d}.tar.gz"], stdout=subprocess.PIPE); V = {}
    def flush(q):
        nonlocal at
        q.sort(key=lambda x: x[0]); cur = []; aim = g.uniform(4, 18)
        def put():
            nonlocal at, cur, aim
            if cur:
                a = []; end = cur[0][0]
                for s, e, x in cur: a += [np.zeros(int(160 * max(0, min(80, s - end))), "int16"), x]; end = e
                a = np.concatenate(a)
                if 40000 < len(a) < 304000 and np.abs(a).max() > 600: A.write(a.tobytes()); J.write(json.dumps(dict(l=l, spk=q[0][3], at=at, n=len(a))) + "\n"); at += len(a)
            cur = []; aim = g.uniform(4, 18)
        for s, e, x, _ in q:
            if cur and (s - cur[-1][1] > 80 or s < cur[-1][1] - 30 or (e - cur[0][0]) / 100 > aim): put()
            cur.append((s, e, x))
        put()
    try:
        with tarfile.open(fileobj=p.stdout, mode="r|gz") as t:
            for m in t:
                if not m.name.endswith(".wav"): continue
                n = os.path.basename(m.name)[:-4]; v, _, s, e = n.rsplit("-", 3); w = wave.open(io.BytesIO(t.extractfile(m).read()))
                if w.getframerate() != 16000: continue
                if v not in V and len(V) > 3: k = next(iter(V)); flush(V.pop(k))
                V.setdefault(v, []).append((int(s), int(e), np.frombuffer(w.readframes(w.getnframes()), "int16"), v))
    except Exception as x: print(l, i, "stopped:", str(x)[:90], flush=True)
    for q in V.values(): flush(q)
    A.close(); J.close(); print(l, i, f"{at / 57.6e6:.1f} h", flush=True)
if __name__ == "__main__":
    os.makedirs("prep", exist_ok=True)
    J = [(l, i) for i in range(20) for l, n in (a.split("=") for a in sys.argv[1:]) if i < int(n)]
    with ProcessPoolExecutor(14) as x: list(x.map(one, J))
    for l in {a.split("=")[0] for a in sys.argv[1:]}:
        at = 0
        with open(f"prep/y-{l}.i16", "wb") as A, open(f"prep/y-{l}.jsonl", "w") as O:
            for _, i in [j for j in J if j[0] == l]:
                f = f"prep/y-{l}-{i}"; A.write(open(f + ".i16", "rb").read())
                for r in map(json.loads, open(f + ".jsonl")): O.write(json.dumps(r | dict(at=r["at"] + at)) + "\n")
                at += os.path.getsize(f + ".i16") // 2; os.remove(f + ".i16"); os.remove(f + ".jsonl")
        print("DONE", l, f"{at / 57.6e6:.0f} h", flush=True)
    print("ALL", flush=True)
