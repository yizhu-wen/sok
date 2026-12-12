"""Shared helpers for the AI-induced (VC + TTS) completion runs for RobustDNN and AWARE.

Kept dependency-light (numpy / soundfile / librosa only) so the same module is
importable from envs/dnn_wm (TF 2.12, py3.8), envs/aware and envs/tts_vc.
"""
import csv
import math
import os
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]
AI_DIR = PROJECT_DIR / "ai_distortions_code"
TEST_FILELIST = AI_DIR / "tts" / "YourTTS" / "ljs_audio_text_test_filelist.txt"
LJS_DIR = Path(os.environ.get("SOK_LJS_DIR", str(PROJECT_DIR / "data" / "LJSpeech-1.1")))
WM_ROOT = PROJECT_DIR / "watermarked_audio"
ATTACK_ROOT = PROJECT_DIR / "ai_distorted"
RESULT_DIR = PROJECT_DIR / "results" / "ai_induced_missing_complete"
SR = 16000

# Exact binomial thresholds for FPR <= 1e-3 under H0: bits ~ Bernoulli(0.5).
#   RobustDNN: 512 bits, k >= 292  -> P = 8.38e-4
#   AWARE:      20 bits, k >= 18   -> P = 2.01e-4
N_BITS = {"robustdnn": 512, "aware": 20}
K_THRESHOLD = {"robustdnn": 292, "aware": 18}


def binom_tail(n, k):
    """P[X >= k] for X ~ Binomial(n, 0.5), exact."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def read_filelist(path=TEST_FILELIST, limit=None):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            name, text = line.split("|", 1)
            rows.append((name.strip(), text.strip()))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def load_audio(path):
    """Mono float32 load, identical to scripts/benchmark_utils.load_audio."""
    import soundfile as sf

    y, sr = sf.read(str(path))
    if y.ndim > 1:
        y = y.mean(axis=1)
    return y.astype(np.float32), sr


def to_16k(y, sr):
    """Same resampling call the reference 13_large_* scripts use before embed/decode."""
    import librosa

    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y


def write_wav(path, y, sr):
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), np.clip(y, -1.0, 1.0), sr, subtype="PCM_16")
    os.replace(tmp, path)  # atomic: a killed run never leaves a truncated wav behind


def audio_stats(y, sr):
    """Validity stats used to make sure silent/broken synthesis is never read as 'removal'."""
    dur = len(y) / float(sr) if sr else 0.0
    rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) if len(y) else float("nan")
    peak = float(np.max(np.abs(y))) if len(y) else float("nan")
    return dur, rms, peak


def append_rows(csv_path, header, rows):
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(header)
        w.writerows(rows)


def read_csv(csv_path):
    with open(csv_path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def list_decode_inputs(args):
    """Resolve the (key, path) pairs a decode run should cover.

    --filelist + --index-named : attack outputs named 1.wav..N.wav in filelist order
    --filelist                 : files named as in the filelist (watermarked / clean dirs)
    neither                    : every *.wav under --dir
    """
    d = Path(args.dir)
    if args.filelist:
        rows = read_filelist(args.filelist, args.limit)
        if args.index_named:
            return [(name, d / f"{i + 1}.wav") for i, (name, _t) in enumerate(rows)]
        return [(name, d / name) for name, _t in rows]
    files = sorted(d.glob("*.wav"))
    if args.limit:
        files = files[: args.limit]
    return [(f.name, f) for f in files]


def add_decode_args(p):
    p.add_argument("--dir", required=True)
    p.add_argument("--filelist")
    p.add_argument("--index-named", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--out-csv", required=True)
    return p
