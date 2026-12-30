"""store.py <fleurs|ls>: turns recordings into prep/<name>.i16 (16 kHz, 16 bit, end to end) and prep/<name>.jsonl"""
import sys, os, io, glob, json, csv, tarfile, numpy as np, soundfile as sf, pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
os.makedirs("prep", exist_ok=True)
LANG = dict(en="en_us", fr="fr_fr", de="de_de", it="it_it", es="es_419", pt="pt_br", el="el_gr", nl="nl_nl", pl="pl_pl", zh="cmn_hans_cn", ja="ja_jp", ko="ko_kr", vi="vi_vn", ar="ar_eg")


def trim(a):                                             # at most 0.4 s of silence at either end
    n = len(a) // 160
    e = np.sqrt((a[:n * 160].reshape(n, 160).astype("f4") ** 2).mean(1)) if n else np.zeros(1)
    on = np.where(e > max(60, e.max() * .02))[0]
    return a[max(0, on[0] - 40) * 160:(on[-1] + 40) * 160] if len(on) else a[:0]


def fleurs(l):
    d = f"data/fleurs/data/{LANG[l]}"
    ref = {r[1]: r[2] for r in csv.reader(open(d + "/train.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE)}
    out = []
    with tarfile.open(d + "/audio/train.tar.gz") as t:
        for m in t:
            n = os.path.basename(m.name)
            if n in ref:
                a, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32")   # stored as floats
                a = trim((np.clip(a, -1, 1) * 32767).astype("int16"))
                if 8000 < len(a) < 16000 * 20:
                    out.append((a.tobytes(), dict(l=l, ref=ref[n])))
    return out


def ls(f):
    out = []
    for r in pq.read_table(f).to_pylist():
        a, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="int16")
        if len(a) < 16000 * 20:
            out.append((a.tobytes(), dict(l="en", spk=r.get("speaker_id"), ref=r["text"])))
    return out


if __name__ == "__main__":
    k = sys.argv[1]
    jobs = dict(fleurs=list(LANG), ls=sorted(f for f in glob.glob("data/ls/**/*.parquet", recursive=True) if "train" in f))[k]
    at = 0
    with ProcessPoolExecutor(7) as x, open(f"prep/{k}.i16", "wb") as A, open(f"prep/{k}.jsonl", "w") as J:
        for part in x.map(globals()[k], jobs):
            for a, r in part:
                A.write(a)
                J.write(json.dumps(r | dict(at=at, n=len(a) // 2), ensure_ascii=False) + "\n")
                at += len(a) // 2
    R = [json.loads(x) for x in open(f"prep/{k}.jsonl")]
    print(k, len(R), "clips", f"{at / 16000 / 3600:.0f} hours")
