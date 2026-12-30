"""train.py <start> <out> <seconds> <peak rate>: with other people talking, write what the start model writes for the clean recording, in all languages"""
import os; os.environ["TOKENIZERS_PARALLELISM"] = "false"
import sys, json, random, time, math, collections, multiprocessing as mp, numpy as np, torch, torch.nn.functional as F
from concurrent.futures import ProcessPoolExecutor
from transformers import AutoProcessor
from model import NAME, load
START, OUT, S, LR = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); random.seed(int(os.environ.get("SEED", 21))); ACC = int(os.environ.get("ACC", 4)); P = AutoProcessor.from_pretrained(NAME); EOS = P.tokenizer.eos_token
ALL = [r for x in open("prep/keep.jsonl") if (r := json.loads(x))["t"] and r["n"] < 20 * 16000]
by = collections.defaultdict(list)
for r in ALL: by[r["l"]].append(r)
A = {k: np.memmap(f"prep/{k}.i16", "int16", "r") for k in {r["k"] for r in ALL}}
print({l: (len(v), round(sum(r["n"] for r in v) / 57.6e6)) for l, v in by.items()}, collections.Counter(r["k"] for r in ALL), flush=True)
get = lambda r: A[r["k"]][r["at"]:r["at"] + r["n"]].astype("f4") / 32768
rms = lambda z: np.sqrt((z ** 2).mean() + 1e-9)


def mix(x, r, g):
    N = np.random.default_rng(g.randrange(2 ** 31)); k = g.random(); level = rms(x)
    if g.random() < .35:                                  # the speaker gets louder and quieter: that is still the speaker
        x = x * 10 ** (np.interp(np.arange(len(x)), np.linspace(0, len(x), 5), [g.uniform(-12, 0) for _ in range(5)]) / 20).astype("f4")
    if k < .12: return x
    a, b = (int(16000 * g.uniform(.2, 4)) if g.random() < .3 else 0 for _ in "ab"); y = np.concatenate([np.zeros(a, "f4"), x, np.zeros(b, "f4")]); n = len(y)       # others are heard before and after
    if k < .87:
        many = g.choice([1, 1, 1, 2, 3, 4, 5, 6, 7]); z = np.zeros(n, "f4")
        for _ in range(many):
            o = g.choice(by[r["l"]] if g.random() < .8 else ALL)
            while o["k"] == r["k"] and o.get("spk", o["at"]) == r.get("spk", r["at"]): o = g.choice(ALL)
            v = get(o); z += np.roll(np.tile(v, n // len(v) + 1), g.randrange(n))[:n] / rms(v) * g.uniform(.5, 1)
        low = 4 if many < 3 else 1
    else:
        f = np.fft.rfft(N.normal(size=n)); f /= np.maximum(np.arange(len(f)), 20) ** g.uniform(0, 1.2); z = np.fft.irfft(f, n).astype("f4"); low = 0
    if g.random() < .5:                                   # they are further away, so there is more of the room in them
        e = np.exp(-np.arange(4000) / g.uniform(400, 1500)) * N.normal(size=4000) * .2; e[0] = 1; z = np.convolve(z, e)[:n].astype("f4")
    return y + z / rms(z) * level * 10 ** (-g.uniform(low, 16) / 20)


def make(job):
    torch.set_num_threads(1); b, seed = job; g = random.Random(seed); o = []
    a = [get(r) for r in b]; m = [mix(x, r, g) for x, r in zip(a, b)]; m = [(x / max(1e-3, np.abs(x).max()) * 10 ** (-g.uniform(0, 25) / 20)).astype("f4") for x in m]
    for s in (m, a):
        p = P.apply_transcription_request(s, language=None, transcript_mode="verbatim", tokenize=False)
        o.append({k: v for k, v in P(audio=s, text=[q + r["t"] + EOS for q, r in zip(p, b)], output_labels=True, padding=True, return_tensors="pt").items() if torch.is_tensor(v)})
    return o


def stream():
    lang = list(by); w = [5 if l == "en" else 1 for l in lang]
    while True:
        q = sorted((random.choice(by[random.choices(lang, w)[0]]) for _ in range(1200)), key=lambda r: r["n"]); B = []; b = []
        for r in q:
            if b and (len(b) + 1) * (r["n"] + 32000) > 170 * 16000 or len(b) == 32: B.append(b); b = []
            b.append(r)
        random.shuffle(B)
        for b in B: yield b, random.randrange(2 ** 31)


if __name__ == "__main__":
    G = stream()
    with ProcessPoolExecutor(18, mp_context=mp.get_context("fork")) as e:
        Q = collections.deque(e.submit(make, next(G)) for _ in range(60)); Q[0].result()
        _, M = load(START); _, T = load(START); M = M.float(); T.requires_grad_(False)
        opt = torch.optim.AdamW(M.parameters(), lr=LR, weight_decay=.01, betas=(.9, .98), fused=True); E = {k: v.clone() for k, v in M.state_dict().items() if v.is_floating_point()}
        BN = [m for m in M.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        M.train(); [m.eval() for m in BN]; t0 = time.time(); st = 0; L = collections.deque(maxlen=300); K = collections.deque(maxlen=300); mark = S / 6
        while (el := time.time() - t0) < S:
            b, c = Q.popleft().result(); Q.append(e.submit(make, next(G))); lr = LR * min(1, st / 400) * (.5 + .5 * math.cos(math.pi * el / S))
            for g in opt.param_groups: g["lr"] = lr
            b, c = ({k: v.to("cuda", non_blocking=True) for k, v in z.items()} for z in (b, c)); y, yc = b["labels"], c["labels"]
            try:
                with torch.autocast("cuda", torch.bfloat16):
                    o = M(**b).logits[y >= 0].float()
                    with torch.no_grad(): q = T(**c).logits[yc >= 0].float()
                    ce = F.cross_entropy(o, y[y >= 0]); kl = F.kl_div(F.log_softmax(o, -1), F.log_softmax(q, -1), log_target=True, reduction="sum") / len(o)
                ((.5 * ce + kl) / ACC).backward()
            except torch.OutOfMemoryError: print("too big", tuple(b["input_features"].shape), flush=True); o = q = ce = kl = None; torch.cuda.empty_cache(); continue
            st += 1
            if st % ACC == 0: torch.nn.utils.clip_grad_norm_(M.parameters(), 1.); opt.step(); opt.zero_grad(set_to_none=True); d = M.state_dict(); torch._foreach_lerp_(list(E.values()), [d[k] for k in E], 1 - min(.999, (1 + st / ACC) / (20 + st / ACC)))
            L.append(ce.item()); K.append(kl.item())
            if el > mark: mark = el + S / 6; print(st, f"{el:.0f}s loss {sum(L) / len(L):.3f} kl {sum(K) / len(K):.3f}", flush=True)
        for q in Q: q.cancel()
    d = M.state_dict(); [d[k].copy_(E[k]) for k in E]; M.to(torch.bfloat16).save_pretrained(OUT); print("SAVED", OUT)
