import os, sys, csv, json, time, math, argparse, subprocess
os.environ.setdefault("NO_TORCH_COMPILE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
from pathlib import Path
import numpy as np

CSV_LIST = Path("results/ai_induced_missing_complete/per_clip_logs/embed_timing_aware_idle_gpu.csv")
PREP_DIR = Path("/tmp/ljspeech40_16k")
OUT_DIR = Path("results/timing_10models")
PROJECT_DIR = Path(".")
SR = 16000

def get_filelist():
    with open(CSV_LIST) as f:
        return [r["file"] for r in csv.DictReader(f)]

def load_clips():
    import soundfile as sf
    clips = []
    for fn in get_filelist():
        y, sr = sf.read(str(PREP_DIR / fn), dtype="float32")
        assert sr == SR
        clips.append((fn, y, len(y) / SR))
    return clips

def summarize(name, device_str, payload_bits, records, notes=""):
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
    with open(OUT_DIR / f"{name}.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"[{name:18s}] dev={device_str:4s} emb={res['embed_s_mean']:.4f}s (RTF={res['embed_rtf']:.4f}) | dec={res['decode_s_mean']:.4f}s (RTF={res['decode_rtf']:.4f}) | clean_acc={res['clean_acc_mean']:.4f}", flush=True)

def run_silentcipher_16k():
    import torch, silentcipher
    dev = torch.device("cuda")
    m = silentcipher.get_model(model_type="16k", device="cpu")
    m.enc_c = m.enc_c.to(dev).eval()
    m.dec_c = m.dec_c.to(dev).eval()
    m.dec_m = [x.to(dev).eval() for x in m.dec_m]
    m.stft = m.stft.to(dev).eval()
    m.device = dev
    bits15 = [1,0,1,1,0,0,1,0,1,1,0,1,0,0,1]
    bits15_np = np.array(bits15)
    clips = load_clips()
    recs = []
    for fn, y, dur in clips:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        orig_p = float(np.mean(y ** 2)) + 1e-12
        yn = y * math.sqrt(m.average_energy_VCTK / orig_p)
        yt = torch.tensor(yn, dtype=torch.float32, device=dev).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            carrier, phase = m.stft.transform(yt.squeeze(1))
            carrier, phase = carrier[:, None], phase[:, None]
            msgs, _ = m.letters_encoding(carrier.shape[3], [bits15])
            msg_enc = m.enc_c.transform_message(torch.tensor(msgs[None], dtype=torch.float32, device=dev))
            carrier_enc = m.enc_c(carrier)
            merged = torch.cat((carrier_enc, carrier.repeat(1, 32, 1, 1), msg_enc.repeat(1, 32, 1, 1)), dim=1)
            mi = m.dec_c(merged, m.config.message_sdr)
            mi = mi * (torch.mean(carrier ** 2, dim=(2, 3), keepdim=True) ** 0.5)
            cr = torch.nn.functional.relu(-mi + carrier)
            m.stft.num_samples = yt.shape[2]
            yw = m.stft.inverse(cr.squeeze(1), phase.squeeze(1)).cpu().numpy()[0, 0] * math.sqrt(orig_p / m.average_energy_VCTK)
        yw = yw[:len(y)].astype(np.float32)
        torch.cuda.synchronize(); emb_s = time.perf_counter() - t0

        torch.cuda.synchronize(); t0 = time.perf_counter()
        p = float(np.mean(yw ** 2)) + 1e-12
        yn2 = yw * math.sqrt(m.average_energy_VCTK / p)
        yt2 = torch.tensor(yn2, dtype=torch.float32, device=dev).unsqueeze(0)
        with torch.no_grad():
            c, _ = m.stft.transform(yt2)
            pred = torch.argmax(m.dec_m[0](c[:, None])[:, 0], dim=1).cpu().numpy()[0]
        # mode across 16-frame blocks
        nb = len(pred) // 16
        acc = 0.0
        if nb > 0:
            blocks = pred[:nb*16].reshape(nb, 16)
            mode_seq = np.array([np.bincount(blocks[:, j], minlength=3).argmax() for j in range(16)])
            ends = np.where(mode_seq == 2)[0]
            if len(ends) > 0:
                rolled = np.roll(mode_seq, -(ends[0] + 1))[:15]
                acc = float(np.mean(rolled == bits15_np))
        torch.cuda.synchronize(); dec_s = time.perf_counter() - t0
        recs.append({"file": fn, "audio_s": dur, "embed_s": emb_s, "decode_s": dec_s, "clean_acc": acc})
    summarize("silentcipher_16k", "cuda", 15, recs, notes="official 16k checkpoint, 15 bits + end marker")

def run_timbre():
    import torch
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
    clips = load_clips()
    recs = []
    for fn, y, dur in clips:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        wmed, _ = _embed(y, SR)
        torch.cuda.synchronize(); emb_s = time.perf_counter() - t0
        torch.cuda.synchronize(); t0 = time.perf_counter()
        accs = _decode_batch([wmed], model_sr)
        torch.cuda.synchronize(); dec_s = time.perf_counter() - t0
        recs.append({"file": fn, "audio_s": dur, "embed_s": emb_s, "decode_s": dec_s, "clean_acc": float(accs[0])})
    summarize("timbre", "cuda", 10, recs)

def run_robustdnn():
    import site
    base = Path(site.getsitepackages()[0]) / "nvidia"
    if "DNN_CUDA_LIBS_SET" not in os.environ and base.exists():
        lib_dirs = [str(p) for p in base.glob("*/lib") if p.is_dir()]
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
        env["DNN_CUDA_LIBS_SET"] = "1"
        env["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
        env["TF_CPP_MIN_LOG_LEVEL"] = "3"
        os.execve(sys.executable, [sys.executable] + sys.argv, env)
    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    assert gpus, "No TF GPU found!"
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    repo_dir = PROJECT_DIR / "repos" / "dnn-audio-watermarking"
    embedder = tf.keras.models.load_model(str(repo_dir / "embedder_model"))
    detector = tf.keras.models.load_model(str(repo_dir / "detector_model"))
    pool_path = repo_dir / "samples" / "message_pool.npy"
    if not pool_path.exists(): pool_path = repo_dir / "dataset" / "message_pool.npy"
    message = np.load(str(pool_path))[0].astype(np.float32)
    message_int = (message >= 0.5).astype(int)
    STEP_SIZE, HOP_LENGTH, WINDOW_LEN = 33216, 511, 1023
    msg_tf = tf.constant(np.tile(message.reshape(1, 1, 512), (16, 2, 1)), dtype=tf.float32)[tf.newaxis]
    def _stft_input(chunk):
        chunk_tf = tf.constant(chunk.astype(np.float32))[tf.newaxis]
        stft = tf.transpose(tf.signal.stft(chunk_tf, WINDOW_LEN, HOP_LENGTH, WINDOW_LEN), perm=[0, 2, 1])
        return tf.stack([tf.math.real(stft), tf.math.imag(stft)], axis=-1)
    clips = load_clips()
    recs = []
    for fn, y, dur in clips:
        t0 = time.perf_counter()
        n = len(y)
        pad_len = STEP_SIZE - (n % STEP_SIZE) if n % STEP_SIZE != 0 else 0
        padded = np.pad(y, (0, pad_len))
        out_chunks = []
        for start in range(0, len(padded), STEP_SIZE):
            stft_in = _stft_input(padded[start:start + STEP_SIZE])
            output = embedder([stft_in, msg_tf])
            stft_out = tf.complex(output[:, :, :, 0], output[:, :, :, 1])
            recovered = tf.signal.inverse_stft(
                tf.transpose(stft_out, perm=[0, 2, 1]),
                WINDOW_LEN, HOP_LENGTH, WINDOW_LEN,
                window_fn=tf.signal.inverse_stft_window_fn(HOP_LENGTH),
            )
            out_chunks.append(recovered.numpy()[0])
        wmed = np.concatenate(out_chunks)[:n].astype(np.float32)
        emb_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        pad_len = STEP_SIZE - (len(wmed) % STEP_SIZE) if len(wmed) % STEP_SIZE != 0 else 0
        padded = np.pad(wmed, (0, pad_len))
        chunks = [_stft_input(padded[s:s + STEP_SIZE]) for s in range(0, len(padded), STEP_SIZE)]
        out_all = detector(tf.concat(chunks, axis=0)).numpy()
        bits = (np.mean((out_all >= 0.5).astype(int), axis=0) >= 0.5).astype(int)
        dec_s = time.perf_counter() - t0
        recs.append({"file": fn, "audio_s": dur, "embed_s": emb_s, "decode_s": dec_s, "clean_acc": float(np.mean(bits == message_int[:len(bits)]))})
    summarize("robustdnn", "cuda", 512, recs)

def run_aware():
    import torch
    sys.path.insert(0, str(PROJECT_DIR / "repos" / "aware" / "src"))
    from aware.utils.models import load
    from aware.service import embed_watermark, detect_watermark
    wm = np.array([1,0,1,1,0,0,1,0,1,1,0,1,0,0,1,0,1,1,0,0], dtype=np.int32)
    embedder, detector = load(name="AWARE")
    clips = load_clips()
    recs = []
    for fn, y, dur in clips:
        torch.cuda.synchronize(); t0 = time.perf_counter()
        wmed = np.asarray(embed_watermark(y.astype(np.float32), SR, wm, embedder), dtype=np.float32)
        wmed = wmed[:min(len(wmed), len(y))]
        torch.cuda.synchronize(); emb_s = time.perf_counter() - t0
        torch.cuda.synchronize(); t0 = time.perf_counter()
        det_bits, _ = detect_watermark(wmed, SR, detector)
        torch.cuda.synchronize(); dec_s = time.perf_counter() - t0
        recs.append({"file": fn, "audio_s": dur, "embed_s": emb_s, "decode_s": dec_s, "clean_acc": float(np.mean(np.array(det_bits) == wm))})
    summarize("aware", "cuda", 20, recs)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    args = ap.parse_args()
    globals()[f"run_{args.method}"]()
