"""RobustDNN (dnn_watermark) embed / decode for the AI-induced completion runs.

Embed and decode logic is copied verbatim from scripts/13_large_dnn.py (same
SavedModels, message_pool.npy[0], SR/STEP_SIZE/HOP/WINDOW, zero-padding and
chunk-averaged bit decision); only file I/O, resumability and per-clip logging
are added.

Run with:  envs/dnn_wm/bin/python scripts/ai_induced/wm_robustdnn.py {embed,decode} ...
"""
import argparse
import os
import sys
import time
from pathlib import Path


def _reexec_with_cuda_env():
    """TF 2.12 needs the pip-installed CUDA 11 libs on LD_LIBRARY_PATH before start-up."""
    if os.environ.get("DNN_CUDA_LIBS_SET") or os.environ.get("DNN_FORCE_CPU"):
        return
    import site

    base = Path(site.getsitepackages()[0]) / "nvidia"
    lib_dirs = [str(p) for p in base.glob("*/lib") if p.is_dir()]
    if not lib_dirs:
        return
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    nvcc_bin = base / "cuda_nvcc" / "bin"
    if nvcc_bin.is_dir():
        env["PATH"] = str(nvcc_bin) + ":" + env.get("PATH", "")
    env["DNN_CUDA_LIBS_SET"] = "1"
    env["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
    os.execve(sys.executable, [sys.executable] + sys.argv, env)


_reexec_with_cuda_env()
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
if os.environ.get("DNN_FORCE_CPU"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

REPO_DIR = C.PROJECT_DIR / "repos" / "dnn-audio-watermarking"
SR = 16000
STEP_SIZE = 33216
HOP_LENGTH = 511
WINDOW_LEN = 1023
DECODE_BATCH = 32


def build():
    import librosa
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"TF {tf.__version__} | GPUs: {gpus}", flush=True)

    embedder = tf.keras.models.load_model(str(REPO_DIR / "embedder_model"))
    detector = tf.keras.models.load_model(str(REPO_DIR / "detector_model"))
    message = np.load(str(REPO_DIR / "samples" / "message_pool.npy"))[0].astype(np.float32)
    message_int = (message >= 0.5).astype(int)
    assert len(message) == 512

    def _stft_input(chunk):
        chunk_tf = tf.constant(chunk.astype(np.float32))[tf.newaxis]
        stft = tf.transpose(tf.signal.stft(chunk_tf, WINDOW_LEN, HOP_LENGTH, WINDOW_LEN), perm=[0, 2, 1])
        return tf.stack([tf.math.real(stft), tf.math.imag(stft)], axis=-1)

    def embed(y, sr):
        y16 = librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y
        n = len(y16)
        pad_len = STEP_SIZE - (n % STEP_SIZE) if n % STEP_SIZE != 0 else 0
        padded = np.pad(y16, (0, pad_len))
        out_chunks = []
        msg_tiled = np.tile(message.reshape(1, 1, 512), (16, 2, 1))
        msg_tf = tf.constant(msg_tiled, dtype=tf.float32)[tf.newaxis]
        for start in range(0, len(padded), STEP_SIZE):
            chunk = padded[start:start + STEP_SIZE]
            stft_in = _stft_input(chunk)
            output = embedder([stft_in, msg_tf])
            stft_out = tf.complex(output[:, :, :, 0], output[:, :, :, 1])
            recovered = tf.signal.inverse_stft(
                tf.transpose(stft_out, perm=[0, 2, 1]),
                WINDOW_LEN,
                HOP_LENGTH,
                WINDOW_LEN,
                window_fn=tf.signal.inverse_stft_window_fn(HOP_LENGTH),
            )
            out_chunks.append(recovered.numpy()[0])
        wmed = np.concatenate(out_chunks)[:n].astype(np.float32)
        return wmed, SR

    def decode_one(y, sr):
        """Returns (bit accuracy, #correct bits) with the reference chunk-averaged decision."""
        y16 = librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y
        pad_len = STEP_SIZE - (len(y16) % STEP_SIZE) if len(y16) % STEP_SIZE != 0 else 0
        padded = np.pad(y16, (0, pad_len))
        chunks = [padded[s:s + STEP_SIZE].astype(np.float32) for s in range(0, len(padded), STEP_SIZE)]
        out_parts = []
        for i in range(0, len(chunks), DECODE_BATCH):
            batch_in = tf.concat([_stft_input(c) for c in chunks[i:i + DECODE_BATCH]], axis=0)
            out_parts.append(detector(batch_in).numpy())
        out_all = np.concatenate(out_parts, axis=0)
        bits_for_audio = (out_all >= 0.5).astype(int)
        bits = (np.mean(bits_for_audio, axis=0) >= 0.5).astype(int)
        correct = int(np.sum(bits == message_int[:len(bits)]))
        return correct / float(len(bits)), correct, len(bits)

    return embed, decode_one, bool(gpus)


def cmd_embed(args):
    embed, _decode, on_gpu = build()
    rows = C.read_filelist(args.filelist, args.limit)
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        rows = rows[i::n]
    out16 = Path(args.out_dir)
    out22 = Path(args.out_22k_dir) if args.out_22k_dir else None
    import librosa

    done = 0
    t_start = time.time()
    for idx, (name, _text) in enumerate(rows):
        dst16 = out16 / name
        dst22 = out22 / name if out22 else None
        if dst16.exists() and (dst22 is None or dst22.exists()):
            continue
        y, sr = C.load_audio(Path(args.clean_dir) / name)
        t0 = time.perf_counter()
        wm, wsr = embed(y, sr)
        dt = time.perf_counter() - t0
        C.write_wav(dst16, wm, wsr)
        if dst22 is not None:
            C.write_wav(dst22, librosa.resample(wm, orig_sr=wsr, target_sr=22050), 22050)
        if args.timing_csv:
            C.append_rows(args.timing_csv, ["file", "audio_seconds", "embed_seconds", "device"],
                          [[name, f"{len(wm) / wsr:.4f}", f"{dt:.5f}", "gpu" if on_gpu else "cpu"]])
        done += 1
        if done % 200 == 0:
            print(f"  embedded {done} new ({idx + 1}/{len(rows)}) in {time.time() - t_start:.0f}s", flush=True)
    print(f"embed done: {done} new files, {len(rows)} in list", flush=True)


def cmd_decode(args):
    _embed, decode_one, _ = build()
    items = C.list_decode_inputs(args)
    done = set()
    if Path(args.out_csv).exists():
        done = {r["key"] for r in C.read_csv(args.out_csv)}
    header = ["key", "path", "acc", "bits_correct", "n_bits", "sr", "duration_s", "rms", "peak"]
    missing = 0
    for n, (key, path) in enumerate(items):
        if key in done:
            continue
        if not path.exists():
            missing += 1
            continue
        y, sr = C.load_audio(path)
        dur, rms, peak = C.audio_stats(y, sr)
        if len(y) == 0 or not np.isfinite(rms):
            C.append_rows(args.out_csv, header, [[key, str(path), "nan", "", "", sr, f"{dur:.4f}", rms, peak]])
            continue
        acc, correct, nbits = decode_one(y, sr)
        C.append_rows(args.out_csv, header,
                      [[key, str(path), f"{acc:.6f}", correct, nbits, sr, f"{dur:.4f}", f"{rms:.6f}", f"{peak:.6f}"]])
        if (n + 1) % 200 == 0:
            print(f"  decoded {n + 1}/{len(items)}", flush=True)
    print(f"decode done: {len(items)} listed, {missing} missing on disk -> {args.out_csv}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--filelist", required=True)
    e.add_argument("--clean-dir", default=str(C.LJS_DIR))
    e.add_argument("--out-dir", required=True)
    e.add_argument("--out-22k-dir")
    e.add_argument("--timing-csv")
    e.add_argument("--limit", type=int)
    e.add_argument("--shard", help="i/n: process rows[i::n] (parallel workers)")
    d = sub.add_parser("decode")
    C.add_decode_args(d)
    args = p.parse_args()
    {"embed": cmd_embed, "decode": cmd_decode}[args.cmd](args)


if __name__ == "__main__":
    main()
