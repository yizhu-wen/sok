import os, sys, csv, json, time, argparse, tempfile, subprocess
os.environ.setdefault("NO_TORCH_COMPILE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
from pathlib import Path
import numpy as np

CSV_LIST = Path("results/ai_induced_missing_complete/per_clip_logs/embed_timing_aware_idle_gpu.csv")
LJSPEECH_WAVS = Path(os.environ.get("SOK_LJS_DIR", "data/LJSpeech-1.1"))  # LJSpeech-1.1/wavs root
PREP_DIR = Path("/tmp/ljspeech40_16k")
OUT_DIR = Path("results/timing_10models")
PROJECT_DIR = Path(".")
SR = 16000

def get_filelist():
    with open(CSV_LIST) as f:
        return [r["file"] for r in csv.DictReader(f)]

def prepare_audio():
    import librosa, soundfile as sf
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    files = get_filelist()
    durs = []
    for fn in files:
        out_p = PREP_DIR / fn
        if not out_p.exists():
            y, sr = librosa.load(str(LJSPEECH_WAVS / fn), sr=SR, mono=True)
            sf.write(str(out_p), y.astype(np.float32), SR, subtype="PCM_16")
            durs.append(len(y) / SR)
        else:
            info = sf.info(str(out_p))
            durs.append(info.duration)
    print(f"Prepared {len(files)} clips in {PREP_DIR}, mean_dur={np.mean(durs):.3f}s (after warmup n={len(durs)-1}, mean={np.mean(durs[1:]):.3f}s)", flush=True)

def load_clips():
    import soundfile as sf
    clips = []
    for fn in get_filelist():
        y, sr = sf.read(str(PREP_DIR / fn), dtype="float32")
        assert sr == SR
        clips.append((fn, y, len(y) / SR))
    return clips

def summarize(name, device_str, payload_bits, records, notes=""):
    # Exclude index 0 (warmup)
    timed = records[1:]
    durs = np.array([r["audio_s"] for r in timed])
    embs = np.array([r["embed_s"] for r in timed])
    decs = np.array([r["decode_s"] for r in timed])
    accs = np.array([r["clean_acc"] for r in timed])
    res = {
        "method": name,
        "device": device_str,
        "payload_bits": payload_bits,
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
        "notes": notes,
        "per_clip": records,
    }
    out_p = OUT_DIR / f"{name}.json"
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[{name:18s}] dev={device_str:4s} emb={res['embed_s_mean']:.4f}s (RTF={res['embed_rtf']:.4f}) | dec={res['decode_s_mean']:.4f}s (RTF={res['decode_rtf']:.4f}) | clean_acc={res['clean_acc_mean']:.4f}", flush=True)
    return res

def run_method(method):
    import torch
    clips = load_clips()
    def sync(dev):
        if "cuda" in str(dev) and torch.cuda.is_available():
            torch.cuda.synchronize()

    if method == "audioseal":
        from audioseal import AudioSeal
        dev = torch.device("cuda")
        gen = AudioSeal.load_generator("audioseal_wm_16bits").to(dev).eval()
        det = AudioSeal.load_detector("audioseal_detector_16bits").to(dev).eval()
        msg = [1,1,0,0,0,1,1,0,0,1,1,0,1,1,0,0]
        msg_t = torch.tensor([msg], dtype=torch.int32, device=dev)
        msg_np = np.array(msg)
        recs = []
        for fn, y, dur in clips:
            sync(dev); t0 = time.perf_counter()
            t = torch.from_numpy(y).float().unsqueeze(0).unsqueeze(0).to(dev)
            with torch.no_grad():
                wm = gen.get_watermark(t, message=msg_t)
                out = (t + wm).squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
            sync(dev); emb_s = time.perf_counter() - t0
            sync(dev); t0 = time.perf_counter()
            td = torch.from_numpy(out).float().unsqueeze(0).unsqueeze(0).to(dev)
            with torch.no_grad():
                _, mout = det.detect_watermark(td)
            bits = (mout.cpu().numpy()[0] > 0.5).astype(int)
            sync(dev); dec_s = time.perf_counter() - t0
            recs.append({"file": fn, "audio_s": dur, "embed_s": emb_s, "decode_s": dec_s, "clean_acc": float(np.mean(bits == msg_np))})
        summarize("audioseal", "cuda", 16, recs)

    elif method == "wavmark":
        import wavmark
        dev = torch.device("cuda")
        model = wavmark.load_model().to(dev).eval()
        payload = np.array([1,0,1,1,0,0,1,0,1,1,0,1,0,0,1,0], dtype=np.int32)
        recs = []
        for fn, y, dur in clips:
            sync(dev); t0 = time.perf_counter()
            wmed, _ = wavmark.encode_watermark(model, y, payload, show_progress=False)
            sync(dev); emb_s = time.perf_counter() - t0
            sync(dev); t0 = time.perf_counter()
            dec, _ = wavmark.decode_watermark(model, wmed.astype(np.float32), show_progress=False)
            sync(dev); dec_s = time.perf_counter() - t0
            acc = 0.0 if dec is None else float(np.mean(dec == payload))
            recs.append({"file": fn, "audio_s": dur, "embed_s": emb_s, "decode_s": dec_s, "clean_acc": acc})
        summarize("wavmark", "cuda", 16, recs, notes="16 payload + 16 sync bits")

    elif method in ("silentcipher_16k", "silentcipher_44k"):
        import silentcipher
        mtype = "16k" if method == "silentcipher_16k" else "44.1k"
        model = silentcipher.get_model(model_type=mtype, device="cuda")
        msg = [123, 45, 67, 89, 12]
        msg_np = np.array(msg)
        recs = []
        for fn, y, dur in clips:
            sync("cuda"); t0 = time.perf_counter()
            enc, _ = model.encode_wav(y, SR, msg, calc_sdr=False)
            enc = np.array(enc, dtype=np.float32)
            if enc.ndim > 1: enc = enc[0]
            sync("cuda"); emb_s = time.perf_counter() - t0
            sync("cuda"); t0 = time.perf_counter()
            out = model.decode_wav(enc, SR, phase_shift_decoding=False)
            sync("cuda"); dec_s = time.perf_counter() - t0
            acc = float(np.mean(np.array(out["messages"][0]) == msg_np)) if (out.get("status") and out.get("messages")) else 0.0
            recs.append({"file": fn, "audio_s": dur, "embed_s": emb_s, "decode_s": dec_s, "clean_acc": acc})
        summarize(method, "cuda", 15 if mtype=="16k" else 40, recs, notes=f"model_type={mtype}, phase_shift_decoding=False")

    elif method.startswith(("fsvc_", "patchwork_", "normspace_")):
        sys.path.insert(0, str(PROJECT_DIR))
        from fsvc_watermarking_gpu import fsvc_watermark_embedding, fsvc_watermark_detection
        from patchwork_multylayer_watermarking_gpu import patchwork_multilayer_watermark_embedding, patchwork_multilayer_watermark_detection
        from norm_space_watermarking_gpu import norm_space_watermark_embedding, norm_space_watermark_detection
        algo, dev_name = method.split("_")
        dev = torch.device(dev_name)
        wm = np.array([1,0,1,0,1,1,0,0,1,0, 1,1,0,1,0,0,1,0,1,1, 0,0,1,1,0,1,0,1,1,0, 0,1,0,1,0,1,1,0,0,1], dtype=int)
        recs = []
        for fn, y, dur in clips:
            sync(dev); t0 = time.perf_counter()
            if algo == "fsvc": wmed = fsvc_watermark_embedding(y, wm, SR, device=dev)
            elif algo == "patchwork": wmed = patchwork_multilayer_watermark_embedding(y, wm, SR, device=dev)
            else: wmed = norm_space_watermark_embedding(y, wm, device=dev)
            wmed = np.asarray(wmed, dtype=np.float32)
            sync(dev); emb_s = time.perf_counter() - t0
            sync(dev); t0 = time.perf_counter()
            if algo == "fsvc": bits = fsvc_watermark_detection(wmed, 40, SR, device=dev)
            elif algo == "patchwork": bits = patchwork_multilayer_watermark_detection(wmed, 40, SR, device=dev)
            else: bits = norm_space_watermark_detection(wmed, 40, device=dev)
            sync(dev); dec_s = time.perf_counter() - t0
            bits = np.asarray(bits)
            n = min(len(bits), 40)
            recs.append({"file": fn, "audio_s": dur, "embed_s": emb_s, "decode_s": dec_s, "clean_acc": float(np.mean(bits[:n] == wm[:n]))})
        summarize(method, dev_name, 40, recs)

    elif method == "aware":
        sys.path.insert(0, str(PROJECT_DIR / "repos" / "aware" / "src"))
        from aware.utils.models import load
        from aware.service import embed_watermark, detect_watermark
        wm = np.array([1,0,1,1,0,0,1,0,1,1,0,1,0,0,1,0,1,1,0,0], dtype=np.int32)
        embedder, detector = load(name="AWARE")
        recs = []
        for fn, y, dur in clips:
            sync("cuda"); t0 = time.perf_counter()
            wmed = np.asarray(embed_watermark(y.astype(np.float32), SR, wm, embedder), dtype=np.float32)
            wmed = wmed[:min(len(wmed), len(y))]
            sync("cuda"); emb_s = time.perf_counter() - t0
            sync("cuda"); t0 = time.perf_counter()
            det_bits, _ = detect_watermark(wmed, SR, detector)
            sync("cuda"); dec_s = time.perf_counter() - t0
            recs.append({"file": fn, "audio_s": dur, "embed_s": emb_s, "decode_s": dec_s, "clean_acc": float(np.mean(np.array(det_bits) == wm))})
        summarize("aware", "cuda", 20, recs)

    elif method == "timbre":
        os.environ.setdefault("NUMBA_THREADING_LAYER", "omp")
        repo_dir = PROJECT_DIR / "repos" / "TimbreWatermarking" / "watermarking_model"
        sys.path.insert(0, str(PROJECT_DIR / "scripts"))
        sys.path.insert(0, str(repo_dir))
        sys.path.insert(0, str(repo_dir / "distortions"))
        os.chdir(str(repo_dir))
        from timbre_eval_utils import load_timbre_model, build_timbre_embed_decode
        dev = torch.device("cuda")
        enc, dec, wm_bits, model_sr = load_timbre_model(PROJECT_DIR, dev)
        _embed, _decode_batch = build_timbre_embed_decode(enc, dec, wm_bits, model_sr, dev, 1, 0, 0, 1)
        recs = []
        for fn, y, dur in clips:
            sync(dev); t0 = time.perf_counter()
            wmed, _ = _embed(y, SR)
            sync(dev); emb_s = time.perf_counter() - t0
            sync(dev); t0 = time.perf_counter()
            accs = _decode_batch([wmed], model_sr)
            sync(dev); dec_s = time.perf_counter() - t0
            recs.append({"file": fn, "audio_s": dur, "embed_s": emb_s, "decode_s": dec_s, "clean_acc": float(accs[0])})
        summarize("timbre", "cuda", 10, recs)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--method", type=str)
    args = ap.parse_args()
    if args.prep:
        prepare_audio()
    if args.method:
        run_method(args.method)
