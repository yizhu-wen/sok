"""AWARE embed / decode for the AI-induced completion runs.

Embed and decode logic is copied from scripts/13_large_aware.py (load(name="AWARE"),
20-bit payload, 16 kHz, per-clip optimisation, truncation to the input length);
only file I/O, resumability, sharding and per-clip logging are added.

AWARE has no trained checkpoint: the detector network is initialised from a fixed
seed inside the package (torch.manual_seed(328656719)), so a decoder started in a
different process sees the same key. `fingerprint` prints a hash of those weights.

Run with:  envs/aware/bin/python scripts/ai_induced/wm_aware.py {embed,decode,fingerprint} ...
"""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

sys.path.insert(0, str(C.PROJECT_DIR / "repos" / "aware" / "src"))

SR = 16000
WATERMARK = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0], dtype=np.int32)


def build():
    import librosa
    import torch
    from aware.service import detect_watermark, embed_watermark
    from aware.utils.models import load

    loaded = load(name="AWARE")
    if loaded is None:
        raise RuntimeError("aware.utils.models.load() returned None")
    embedder, detector = loaded
    device = str(embedder.device)
    print(f"AWARE loaded | torch {torch.__version__} | device {device}", flush=True)

    def embed(y, sr):
        y16 = librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y
        wmed = embed_watermark(y16.astype(np.float32), SR, WATERMARK, embedder)
        wmed = np.array(wmed, dtype=np.float32)
        n = min(len(wmed), len(y16))
        return wmed[:n], SR

    def decode_one(y, sr):
        y16 = librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y
        detected = detect_watermark(y16, SR, detector)
        bits = detected[0] if isinstance(detected, tuple) else detected
        conf = float(detected[1]) if isinstance(detected, tuple) and len(detected) > 1 else float("nan")
        bits = np.array(bits)
        n = min(len(bits), len(WATERMARK))
        if n == 0:
            return float("nan"), 0, 0, conf
        correct = int(np.sum(bits[:n] == WATERMARK[:n]))
        return correct / float(n), correct, n, conf

    def fingerprint():
        h = hashlib.sha256()
        for k, v in sorted(embedder.detection_net.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    return embed, decode_one, fingerprint, device


def cmd_embed(args):
    embed, _d, _f, device = build()
    rows = C.read_filelist(args.filelist, args.limit)
    if args.shard:
        i, n = (int(v) for v in args.shard.split("/"))
        rows = rows[i::n]
    out16 = Path(args.out_dir)
    out22 = Path(args.out_22k_dir) if args.out_22k_dir else None
    import librosa

    done = failed = 0
    t_start = time.time()
    for idx, (name, _text) in enumerate(rows):
        dst16 = out16 / name
        dst22 = out22 / name if out22 else None
        if dst16.exists() and (dst22 is None or dst22.exists()):
            continue
        y, sr = C.load_audio(Path(args.clean_dir) / name)
        t0 = time.perf_counter()
        try:
            wm, wsr = embed(y, sr)
        except Exception as exc:  # e.g. AWARE's silence check
            failed += 1
            print(f"  EMBED FAILED {name}: {type(exc).__name__}: {exc}", flush=True)
            continue
        dt = time.perf_counter() - t0
        C.write_wav(dst16, wm, wsr)
        if dst22 is not None:
            C.write_wav(dst22, librosa.resample(wm, orig_sr=wsr, target_sr=22050), 22050)
        if args.timing_csv:
            C.append_rows(args.timing_csv, ["file", "audio_seconds", "embed_seconds", "device", "concurrent_workers"],
                          [[name, f"{len(wm) / wsr:.4f}", f"{dt:.5f}", device, args.shard.split("/")[1] if args.shard else 1]])
        done += 1
        if done % 25 == 0:
            print(f"  embedded {done} new ({idx + 1}/{len(rows)}) in {time.time() - t_start:.0f}s", flush=True)
    print(f"embed done: {done} new files, {failed} failed, {len(rows)} in list", flush=True)


def cmd_decode(args):
    _e, decode_one, _f, _dev = build()
    items = C.list_decode_inputs(args)
    done = set()
    if Path(args.out_csv).exists():
        done = {r["key"] for r in C.read_csv(args.out_csv)}
    header = ["key", "path", "acc", "bits_correct", "n_bits", "sr", "duration_s", "rms", "peak", "confidence"]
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
            C.append_rows(args.out_csv, header, [[key, str(path), "nan", "", "", sr, f"{dur:.4f}", rms, peak, ""]])
            continue
        acc, correct, nbits, conf = decode_one(y, sr)
        C.append_rows(args.out_csv, header,
                      [[key, str(path), f"{acc:.6f}", correct, nbits, sr, f"{dur:.4f}", f"{rms:.6f}", f"{peak:.6f}", f"{conf:.6f}"]])
        if (n + 1) % 200 == 0:
            print(f"  decoded {n + 1}/{len(items)}", flush=True)
    print(f"decode done: {len(items)} listed, {missing} missing on disk -> {args.out_csv}", flush=True)


def cmd_fingerprint(_args):
    _e, _d, fingerprint, _dev = build()
    print("detector_state_sha256", fingerprint())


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
    sub.add_parser("fingerprint")
    args = p.parse_args()
    {"embed": cmd_embed, "decode": cmd_decode, "fingerprint": cmd_fingerprint}[args.cmd](args)


if __name__ == "__main__":
    main()
