import json, time, subprocess
from pathlib import Path
import numpy as np, soundfile as sf

with open("/out/audioseal.json") as f:
    order = [r["file"] for r in json.load(f)["per_clip"]]
hex_msg = "0102030405060708090a0b0c0d0e0f10"
recs = []
out_wav = Path("/dev/shm/awm_out.wav")
for fn in order:
    in_wav = Path("/data") / fn
    dur = sf.info(str(in_wav)).duration
    t0 = time.perf_counter()
    r1 = subprocess.run(["/usr/local/bin/audiowmark", "add", str(in_wav), str(out_wav), hex_msg], capture_output=True)
    emb_s = time.perf_counter() - t0
    assert r1.returncode == 0, r1.stderr.decode()
    t0 = time.perf_counter()
    r2 = subprocess.run(["/usr/local/bin/audiowmark", "get", str(out_wav)], capture_output=True, text=True)
    dec_s = time.perf_counter() - t0
    acc = 1.0 if hex_msg in r2.stdout else 0.0
    recs.append({"file": fn, "audio_s": dur, "embed_s": emb_s, "decode_s": dec_s, "clean_acc": acc})
timed = recs[1:]
durs = np.array([r["audio_s"] for r in timed])
embs = np.array([r["embed_s"] for r in timed])
decs = np.array([r["decode_s"] for r in timed])
accs = np.array([r["clean_acc"] for r in timed])
res = {
    "method": "audiowmark",
    "device": "cpu",
    "payload_bits": 128,
    "n_warmup": 1,
    "n_timed": len(timed),
    "audio_s_mean": round(float(durs.mean()), 4),
    "audio_s_total": round(float(durs.sum()), 4),
    "embed_s_mean": round(float(embs.mean()), 5),
    "embed_s_std": round(float(embs.std(ddof=1)), 5),
    "embed_s_median": round(float(np.median(embs)), 5),
    "embed_s_p95": round(float(np.percentile(embs, 95)), 5),
    "embed_rtf": round(float(embs.sum() / durs.sum()), 5),
    "decode_s_mean": round(float(decs.mean()), 5),
    "decode_s_std": round(float(decs.std(ddof=1)), 5),
    "decode_s_median": round(float(np.median(decs)), 5),
    "decode_s_p95": round(float(np.percentile(decs, 95)), 5),
    "decode_rtf": round(float(decs.sum() / durs.sum()), 5),
    "clean_acc_mean": round(float(accs.mean()), 4),
    "notes": "C++ CLI binary (audiowmark add/get) on CPU with /dev/shm temp file",
    "per_clip": recs,
}
with open("/out/audiowmark.json", "w") as f:
    json.dump(res, f, indent=2)
em, er, dm, dr, ca = res["embed_s_mean"], res["embed_rtf"], res["decode_s_mean"], res["decode_rtf"], res["clean_acc_mean"]
print(f"[audiowmark        ] dev=cpu  emb={em:.4f}s (RTF={er:.4f}) | dec={dm:.4f}s (RTF={dr:.4f}) | clean_acc={ca:.4f}", flush=True)
