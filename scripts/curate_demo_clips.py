#!/usr/bin/env python3
"""Curate the listening examples shown on the project page.

`scripts/build_reviewer_audio_demo.py` renders one MP3 preview per setting
(702 clips). The project page only needs a small, representative subset, so
this script keeps the clips listed in SELECTION, gives each a display label,
renders a magnitude spectrogram (0-8 kHz, the 16 kHz evaluation band) next to
it, and rewrites `demo_audio_clips/manifest.json` to that subset.

    python3 scripts/curate_demo_clips.py          # keep subset, draw spectrograms
    python3 scripts/curate_demo_clips.py --prune  # also delete unlisted MP3s

Re-running on an already curated manifest is a no-op apart from redrawing the
spectrograms. Requires numpy, scipy, soundfile (libsndfile >= 1.1 for MP3),
matplotlib and Pillow.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[1]
CLIP_DIR = ROOT / "demo_audio_clips"
MANIFEST = CLIP_DIR / "manifest.json"
SPEC_DIR = CLIP_DIR / "spectrograms"

SPEECH, MUSIC = "LJSpeech-1.1", "m4singer"

# (category, distortion, setting suffix or exact setting, source_group, label)
DIGITAL = [
    ("Pitch Shift", "+12.5", "Pitch shift", "+12.5 cents"),
    ("Pitch Shift", "+100", "Pitch shift", "+100 cents"),
    ("Time Stretch", "+0.9", "Time stretch", "0.9×"),
    ("Time Stretch", "+1.5", "Time stretch", "1.5×"),
    ("Cutting Audio", "+50", "Audio cutting", "50% zeroed"),
    ("Cutting Audio", "+95", "Audio cutting", "95% zeroed"),
    ("Gaussian Noise", "+20", "Gaussian noise", "SNR 20 dB"),
    ("Background Noise", "DKITCHEN", "Background noise", "DEMAND kitchen, SNR 0 dB"),
    ("Reverberation", "bin lecture", "Reverberation", "lecture-room RIR"),
    ("Low Pass Filter", "+2000", "Low-pass filter", "2 kHz cutoff"),
    ("High Pass Filter", "+1000", "High-pass filter", "1 kHz cutoff"),
    ("Mp3 Compression", "+16", "MP3 compression", "16 kbps"),
    ("Resampling", "+4", "Resampling", "16 → 4 → 16 kHz"),
    ("Bitcrush", "+4", "Bitcrush", "4 bits"),
    ("Sample Suppression", "+10", "Sample suppression", "10% of samples"),
]

PHYSICAL = [
    ("Re-recording distance", "close, Timbre", "Re-recording", "0.5 m, default devices"),
    ("Re-recording distance", "med, Timbre", "Re-recording", "2.5 m, default devices"),
    ("Re-recording distance", "far, Timbre", "Re-recording", "5 m, default devices"),
    ("Device variation", "Hyperx Mic, Timbre", "Device swap", "HyperX USB mic, 0.5 m"),
    ("Device variation", "Logitech Speaker, Timbre", "Device swap", "Logitech speaker, 0.5 m"),
]

AI = [
    ("Voice conversion", "AdaInVC, Timbre, Watermark-removal output", "Voice conversion", "AdaIN-VC (zero-shot)"),
    ("Voice conversion", "FragmentVC, Timbre, Watermark-removal output", "Voice conversion", "FragmentVC (zero-shot)"),
    ("Voice conversion", "YourTTS VC, Timbre, Watermark-removal output", "Voice conversion", "YourTTS-VC (zero-shot)"),
    ("Voice conversion", "MediumVC, Timbre, Watermark-removal output", "Voice conversion", "MediumVC (few-shot)"),
    ("Voice conversion", "RVC, Timbre, Watermark-removal output", "Voice conversion", "RVC (fine-tuned)"),
    ("TTS regeneration", "YourTTS, Timbre, Default", "Text-to-speech", "YourTTS (zero-shot)"),
    ("TTS regeneration", "Tacotron2, Timbre, Griffin-Lim", "Text-to-speech", "Tacotron 2 + G-Lim"),
    ("TTS regeneration", "Tacotron2, Timbre, Universal HiFi-GAN", "Text-to-speech", "Tacotron 2 + H-GAN"),
    ("TTS regeneration", "Tacotron2, Timbre, Fine-tuned HiFi-GAN", "Text-to-speech", "Tacotron 2 + H-GAN*"),
    ("TTS regeneration", "FastSpeech2, Timbre, Griffin-Lim", "Text-to-speech", "FastSpeech 2 + G-Lim"),
    ("TTS regeneration", "FastSpeech2, Timbre, Universal HiFi-GAN", "Text-to-speech", "FastSpeech 2 + H-GAN"),
    ("TTS regeneration", "FastSpeech2, Timbre, Fine-tuned HiFi-GAN", "Text-to-speech", "FastSpeech 2 + H-GAN*"),
]


def selection():
    """Yield (category, distortion, exact setting, source_group, attack, level, column)."""
    for dist, suffix, attack, level in DIGITAL:
        for group, kind in ((SPEECH, "speech"), (MUSIC, "music")):
            yield ("Digital-level", dist, f"{kind}, {group}, setting {suffix}", group,
                   attack, level, "Speech (LJSpeech)" if kind == "speech" else "Music (M4Singer)")
    for dist, setting, attack, level in PHYSICAL:
        yield ("Physical-level", dist, setting, "Timbre", attack, level, "Timbre")
    for dist, setting, attack, level in AI:
        yield ("AI-induced", dist, setting, "Timbre", attack, level, "Timbre")


def draw_spectrogram(mp3: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    y, sr = sf.read(mp3, always_2d=True)
    y = y.mean(axis=1)
    nper = int(round(0.032 * sr))
    f, t, z = stft(y, fs=sr, nperseg=nper, noverlap=nper * 3 // 4)
    mag = np.abs(z)
    db = 20 * np.log10(np.maximum(mag, 1e-10) / max(mag.max(), 1e-10))
    keep = f <= 8000

    fig, ax = plt.subplots(figsize=(4.8, 1.6), dpi=125)
    ax.pcolormesh(t, f[keep] / 1000, db[keep], cmap="magma", vmin=-80, vmax=0,
                  shading="auto", rasterized=True)
    ax.set_ylim(0, 8)
    ax.set_yticks([0, 4, 8])
    ax.set_ylabel("kHz", fontsize=9, labelpad=2)
    ax.set_xlabel("s", fontsize=9, labelpad=1)
    ax.tick_params(labelsize=8, length=2, pad=1)
    for side in ax.spines.values():
        side.set_linewidth(0.5)
    fig.tight_layout(pad=0.3)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    Image.open(buf).convert("RGB").save(out, "WEBP", quality=82, method=6)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prune", action="store_true", help="delete MP3s not in the subset")
    args = ap.parse_args()

    rows = json.loads(MANIFEST.read_text())
    index = {(r["category"], r["distortion"], r["setting"], r["source_group"]): r for r in rows}

    SPEC_DIR.mkdir(exist_ok=True)
    curated = []
    for cat, dist, setting, group, attack, level, column in selection():
        r = index.get((cat, dist, setting, group))
        if r is None:
            raise SystemExit(f"missing clip: {cat} / {dist} / {setting} / {group}")
        r = dict(r)
        mp3 = ROOT / r["clip"]
        spec = SPEC_DIR / (mp3.stem + ".webp")
        draw_spectrogram(mp3, spec)
        r.update(attack=attack, level=level, column=column,
                 spectrogram=str(spec.relative_to(ROOT)))
        curated.append(r)

    MANIFEST.write_text(json.dumps(curated, indent=2, ensure_ascii=False) + "\n")
    keep = {Path(r["clip"]).name for r in curated}
    stale = [p for p in CLIP_DIR.glob("*.mp3") if p.name not in keep]
    for p in SPEC_DIR.glob("*.webp"):
        if p.stem + ".mp3" not in keep:
            p.unlink()
    if args.prune:
        for p in stale:
            p.unlink()
    print(f"kept {len(curated)} clips; {'removed' if args.prune else 'unlisted'} {len(stale)} MP3s")


if __name__ == "__main__":
    main()
