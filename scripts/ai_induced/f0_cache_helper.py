"""Pre-fill a Coqui FastSpeech2 f0 cache in parallel with (or ahead of) the trainer's own precompute.

Coqui's F0Dataset computes pYIN f0 with a handful of workers and skips files already present, so
this helper writes exactly the same `<base64 name>_pitch.npy` files (same AudioProcessor settings
as ai_distortions_code/tts/FastSpeech2/train.py), walking the metadata from the END so that it
meets the trainer's forward pass in the middle. Files are written atomically.

  envs/tts_vc/bin/python scripts/ai_induced/f0_cache_helper.py <run_dir> [--workers 6] [--verify 3]
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_ap = None


def _init():
    global _ap
    from TTS.config.shared_configs import BaseAudioConfig
    from TTS.utils.audio import AudioProcessor

    cfg = BaseAudioConfig(sample_rate=22050, do_trim_silence=True, trim_db=60.0, signal_norm=False, mel_fmin=0.0,
                          mel_fmax=8000, spec_gain=1.0, log_func="np.log", ref_level_db=20, preemphasis=0.0)
    _ap = AudioProcessor(cfg)


def _pitch(wav):
    return _ap.compute_f0(_ap.load_wav(str(wav)))


def _work(task):
    wav, out = task
    if os.path.exists(out):
        return 0
    pitch = _pitch(wav)
    tmp = out + f".{os.getpid()}.tmp.npy"
    np.save(tmp, pitch)
    os.replace(tmp, out)
    return 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--verify", type=int, default=0, help="recompute N existing cache files and compare, then exit")
    args = p.parse_args()
    from TTS.tts.datasets.dataset import string2filename

    run = Path(args.run_dir)
    cache = run / "f0_cache"
    cache.mkdir(exist_ok=True)
    stems = [line.split("|", 1)[0] for line in open(run / "dataset" / "metadata.csv", encoding="utf-8") if line.strip()]
    tasks = [(run / "dataset" / "wavs" / f"{s}.wav", str(cache / (string2filename(f"#wavs/{s}") + "_pitch.npy"))) for s in stems]
    if args.verify:
        _init()
        have = [t for t in tasks if os.path.exists(t[1])][: args.verify]
        for wav, out in have:
            a, b = np.load(out), _pitch(wav)
            print(Path(out).name, "identical" if a.shape == b.shape and np.array_equal(a, b) else f"DIFFERENT {a.shape} {b.shape}")
        return
    done = 0
    with Pool(args.workers, initializer=_init) as pool:
        for i, n in enumerate(pool.imap(_work, reversed(tasks), chunksize=4)):
            done += n
            if (i + 1) % 500 == 0:
                print(f"visited {i + 1}/{len(tasks)}, computed {done}", flush=True)
    print(f"helper done: computed {done} f0 files", flush=True)


if __name__ == "__main__":
    main()
