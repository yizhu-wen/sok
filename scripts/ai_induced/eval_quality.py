"""Per-utterance ViSQOL (speech mode) and SECS against the clean reference utterance.

Uses the benchmark's own implementations so numbers are comparable with the
existing AI-induced_quality sheet:
  * ViSQOL: scripts/benchmark_utils.compute_visqol(mode="speech") with the
    loading/resampling of scripts/enrich_demo_audio_metrics.compute_visqol
    (degraded signal resampled to the reference rate, both cut to the shorter length).
  * SECS:   Resemblyzer VoiceEncoder on CPU, preprocess_wav(Path) + dot product,
    exactly as scripts/resemblyzer_secs_server.py.

Run with:  envs/aware/bin/python scripts/ai_induced/eval_quality.py --dir ... --out-csv ...
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

sys.path.insert(0, str(C.PROJECT_DIR / "scripts"))

_state = {}


def _init():
    import torch

    torch.set_num_threads(1)
    import benchmark_utils as bu
    from resemblyzer import VoiceEncoder

    _state["bu"] = bu
    _state["encoder"] = VoiceEncoder(verbose=False, device="cpu")


def _score(task):
    key, ref_path, deg_path = task
    import librosa
    from resemblyzer import preprocess_wav

    bu = _state["bu"]
    out = {"key": key, "path": str(deg_path), "ref": str(ref_path), "visqol": float("nan"), "secs": float("nan"),
           "sr": "", "duration_s": "", "rms": "", "peak": ""}
    try:
        ref, ref_sr = C.load_audio(ref_path)
        deg, deg_sr = C.load_audio(deg_path)
        dur, rms, peak = C.audio_stats(deg, deg_sr)
        out.update(sr=deg_sr, duration_s=f"{dur:.4f}", rms=f"{rms:.6f}", peak=f"{peak:.6f}")
        if deg_sr != ref_sr:
            deg_v = librosa.resample(deg, orig_sr=deg_sr, target_sr=ref_sr).astype(np.float32)
        else:
            deg_v = deg
        out["visqol"] = bu.compute_visqol(ref, deg_v, ref_sr, mode="speech")
    except Exception as exc:
        out["error"] = f"visqol {type(exc).__name__}: {exc}"
    try:
        enc = _state["encoder"]
        ref_embed = enc.embed_utterance(preprocess_wav(Path(ref_path)))
        deg_embed = enc.embed_utterance(preprocess_wav(Path(deg_path)))
        out["secs"] = float(np.dot(ref_embed, deg_embed))
    except Exception as exc:
        out["error"] = (out.get("error", "") + f" secs {type(exc).__name__}: {exc}").strip()
    return out


def main():
    p = argparse.ArgumentParser()
    C.add_decode_args(p)
    p.add_argument("--ref-dir", default=str(C.LJS_DIR), help="clean reference wavs named as in the filelist")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if not args.filelist:
        p.error("--filelist is required (reference utterances are resolved by filelist name)")

    items = C.list_decode_inputs(args)
    done = set()
    if Path(args.out_csv).exists():
        done = {r["key"] for r in C.read_csv(args.out_csv)}
    tasks = [(key, Path(args.ref_dir) / key, path) for key, path in items if key not in done and path.exists()]
    missing = sum(1 for key, path in items if not path.exists())
    header = ["key", "path", "ref", "visqol", "secs", "sr", "duration_s", "rms", "peak", "error"]
    n = 0
    with Pool(args.workers, initializer=_init) as pool:
        for out in pool.imap(_score, tasks, chunksize=4):
            C.append_rows(args.out_csv, header, [[out.get(h, "") for h in header]])
            n += 1
            if n % 100 == 0:
                print(f"  scored {n}/{len(tasks)}", flush=True)
    print(f"quality done: {len(items)} listed, {n} newly scored, {missing} missing on disk -> {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
