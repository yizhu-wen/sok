#!/usr/bin/env python3
"""
Experiment 2: Controlled Single-Architecture Ablation on Pretrained Timbre.
Holds encoder, decoder, payload (10 bits), dataset (30 LibriSpeech test-clean 4.0s clips),
and residual energy / per-frame amplitude strictly constant to isolate two core design axes:
  Part A: Spectral Coverage of Watermark Residual (Full-band 0-8kHz vs 0-4kHz vs 1-8kHz vs 1-4kHz vs 4-8kHz),
          all RMS-energy-matched to the original Timbre watermark residual (~22 dB SNR).
  Part B: Temporal Repetition Density (Dense 100% vs Interleaved 50% vs Single 1.0s Localized Block 25%),
          evaluated under cutting, random short cropping, time stretching, and composite MP3+crop.
"""

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import warnings
import yaml
import numpy as np
import soundfile as sf
import torch
import librosa
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import uniform_filter1d
from pesq import pesq as pesq_fn
import imageio_ffmpeg

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data", "librispeech_50")
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
SR = 16000
CLIP_SEC = 4.0
CLIP_SAMPLES = int(SR * CLIP_SEC)
N_CLIPS = 30
SEED = 2026
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_timbre():
    orig_cwd = os.getcwd()
    wm_root = os.path.abspath(os.path.join(PROJECT_DIR, "repos", "TimbreWatermarking", "watermarking_model"))
    sys.path.insert(0, wm_root)
    sys.path.insert(0, os.path.join(wm_root, "distortions"))
    from model.conv2_mel_modules import Encoder, Decoder

    p_cfg = yaml.load(open(os.path.join(wm_root, "config/process.yaml")), Loader=yaml.FullLoader)
    m_cfg = yaml.load(open(os.path.join(wm_root, "config/model.yaml")), Loader=yaml.FullLoader)
    ckpt = torch.load(
        os.path.join(wm_root, "results/ckpt/pth/compressed_none-conv2_ep_20_2023-01-17_23_01_01.pth.tar"),
        map_location="cpu",
        weights_only=False,
    )
    msg_len = ckpt["encoder"]["msg_linear_in.fc_layer.fc_layer.linear.weight"].shape[1]
    os.chdir(wm_root)
    enc = Encoder(
        p_cfg, m_cfg, msg_len, p_cfg["audio"]["win_len"], m_cfg["dim"]["embedding"],
        nlayers_encoder=m_cfg["layer"]["nlayers_encoder"], attention_heads=m_cfg["layer"]["attention_heads_encoder"],
    )
    dec = Decoder(
        p_cfg, m_cfg, msg_len, p_cfg["audio"]["win_len"], m_cfg["dim"]["embedding"],
        nlayers_decoder=m_cfg["layer"]["nlayers_decoder"], attention_heads=m_cfg["layer"]["attention_heads_decoder"],
    )
    os.chdir(orig_cwd)
    enc.load_state_dict(ckpt["encoder"])
    dec.load_state_dict(ckpt["decoder"], strict=False)
    enc.eval()
    dec.eval()
    dec.robust = False
    dec = dec.to(DEVICE)
    dec.stft = dec.stft.to(DEVICE)
    return enc, dec, msg_len


def filter_band(sig, low_hz=None, high_hz=None, order=8):
    nyq = SR / 2.0
    if low_hz is None and high_hz is None:
        return sig.astype(np.float32)
    elif low_hz is None:
        sos = butter(order, high_hz / nyq, btype="low", output="sos")
    elif high_hz is None:
        sos = butter(order, low_hz / nyq, btype="high", output="sos")
    else:
        sos = butter(order, [low_hz / nyq, high_hz / nyq], btype="band", output="sos")
    return sosfiltfilt(sos, sig).astype(np.float32)


def rms_match(target_rms, sig):
    cur_rms = float(np.sqrt(np.mean(sig ** 2) + 1e-12))
    return (sig * (target_rms / cur_rms)).astype(np.float32)


def smooth_mask(mask, fade_samples=160):
    return uniform_filter1d(mask.astype(np.float32), size=fade_samples).astype(np.float32)


def atk_mp3(y, bitrate="128k"):
    with tempfile.TemporaryDirectory() as td:
        wav_in = os.path.join(td, "in.wav")
        mp3_tmp = os.path.join(td, "tmp.mp3")
        wav_out = os.path.join(td, "out.wav")
        sf.write(wav_in, y, SR, subtype="PCM_16")
        subprocess.run([FFMPEG_EXE, "-y", "-loglevel", "error", "-i", wav_in, "-b:a", bitrate, mp3_tmp], check=True)
        subprocess.run([FFMPEG_EXE, "-y", "-loglevel", "error", "-i", mp3_tmp, "-ar", str(SR), "-ac", "1", wav_out], check=True)
        y_out, _ = sf.read(wav_out)
    return (y_out[:len(y)] if len(y_out) >= len(y) else np.pad(y_out, (0, len(y) - len(y_out)))).astype(np.float32)


def atk_pitch(y, cents):
    r = 2.0 ** (cents / 1200.0)
    with tempfile.TemporaryDirectory() as td:
        wav_in = os.path.join(td, "in.wav")
        wav_out = os.path.join(td, "out.wav")
        sf.write(wav_in, y, SR, subtype="PCM_16")
        subprocess.run(
            [FFMPEG_EXE, "-y", "-loglevel", "error", "-i", wav_in,
             "-af", f"asetrate={SR * r:.4f},aresample={SR},atempo={1.0 / r:.6f}", wav_out],
            check=True,
        )
        y_out, _ = sf.read(wav_out)
    return (y_out[:len(y)] if len(y_out) >= len(y) else np.pad(y_out, (0, len(y) - len(y_out)))).astype(np.float32)


def atk_stretch(y, rate):
    with tempfile.TemporaryDirectory() as td:
        wav_in = os.path.join(td, "in.wav")
        wav_out = os.path.join(td, "out.wav")
        sf.write(wav_in, y, SR, subtype="PCM_16")
        subprocess.run(
            [FFMPEG_EXE, "-y", "-loglevel", "error", "-i", wav_in, "-af", f"atempo={rate:.6f}", wav_out],
            check=True,
        )
        y_out, _ = sf.read(wav_out)
    return y_out.astype(np.float32)


def eval_timbre_batch(dec, wav_list, msgs):
    # All clips in wav_list have equal length -> single fast batched forward on MPS
    L = min(len(w) for w in wav_list)
    arr = np.stack([w[:L] for w in wav_list], axis=0)
    xt = torch.tensor(arr, dtype=torch.float32, device=DEVICE).unsqueeze(1)
    with torch.no_grad():
        dec_out = dec.test_forward(xt)[:, 0, :].cpu().numpy()
    preds = (dec_out >= 0).astype(int)
    accs = [float(np.mean(p == m)) for p, m in zip(preds, msgs)]
    tprs = [1.0 if int(np.sum(p == m)) == len(m) else 0.0 for p, m in zip(preds, msgs)]
    return round(100.0 * float(np.mean(accs)), 1), round(100.0 * float(np.mean(tprs)), 1)


def snr_db(clean, wm):
    diff = wm - clean
    return float(10.0 * np.log10((np.mean(clean ** 2) + 1e-12) / (np.mean(diff ** 2) + 1e-12)))


def main():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith(".wav")])
    clips = []
    for fn in files:
        y, sr = sf.read(os.path.join(DATA_DIR, fn))
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        if len(y) >= CLIP_SAMPLES:
            clips.append((fn, y[:CLIP_SAMPLES].astype(np.float32)))
        elif len(y) >= int(3.0 * SR):
            clips.append((fn, np.pad(y, (0, CLIP_SAMPLES - len(y))).astype(np.float32)))
        if len(clips) >= N_CLIPS:
            break

    t_enc, t_dec, t_bits = load_timbre()
    print(f"Loaded {len(clips)} clips and pretrained Timbre ({t_bits}-bit) on {DEVICE}.", flush=True)

    # Embed once and extract residuals
    base_data = []
    band_energies = {"0-1kHz": [], "1-4kHz": [], "4-8kHz": []}
    for fn, y in clips:
        x = torch.tensor(y, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        m_t = torch.randint(0, 2, (1, 1, t_bits)).float() * 2 - 1
        with torch.no_grad():
            xw, _ = t_enc.test_forward(x, m_t)
        yw = xw[0, 0].numpy()[:CLIP_SAMPLES].astype(np.float32)
        delta = (yw - y).astype(np.float32)
        msg_bin = (m_t[0, 0].numpy() >= 0).astype(int)
        base_data.append((fn, y, yw, delta, msg_bin))

        fft_pow = np.abs(np.fft.rfft(delta)) ** 2
        freqs = np.fft.rfftfreq(len(delta), d=1.0 / SR)
        tot = float(np.sum(fft_pow) + 1e-12)
        band_energies["0-1kHz"].append(float(np.sum(fft_pow[(freqs >= 0) & (freqs < 1000)]) / tot))
        band_energies["1-4kHz"].append(float(np.sum(fft_pow[(freqs >= 1000) & (freqs < 4000)]) / tot))
        band_energies["4-8kHz"].append(float(np.sum(fft_pow[(freqs >= 4000)]) / tot))

    spectral_profile = {k: round(100.0 * float(np.mean(v)), 2) for k, v in band_energies.items()}
    print(f"Native Timbre residual spectral energy: {spectral_profile}", flush=True)

    # ============================================================
    # PART A: Controlled Spectral Coverage Ablation (RMS-matched)
    # ============================================================
    freq_variants = [
        ("Full-band (0-8 kHz)", None, None),
        ("Low+Mid (0-4 kHz)", None, 4000),
        ("Mid+High (1-8 kHz)", 1000, None),
        ("Mid-band (1-4 kHz)", 1000, 4000),
        ("High-band (4-8 kHz)", 4000, None),
    ]
    freq_attacks = [
        ("Clean", lambda y: y),
        ("LP 4000 Hz", lambda y: filter_band(y, None, 4000)),
        ("LP 2000 Hz", lambda y: filter_band(y, None, 2000)),
        ("HP 1500 Hz", lambda y: filter_band(y, 1500, None)),
        ("HP 3000 Hz", lambda y: filter_band(y, 3000, None)),
        ("Pitch +25c", lambda y: atk_pitch(y, 25.0)),
        ("Pitch +50c", lambda y: atk_pitch(y, 50.0)),
        ("MP3+Pitch +50c", lambda y: atk_pitch(atk_mp3(y, "128k"), 50.0)),
    ]

    print("\n=== Part A: Controlled Spectral Coverage Ablation (RMS-Matched) ===", flush=True)
    part_a_rows = []
    msgs = [b[4] for b in base_data]
    for v_name, lo, hi in freq_variants:
        v_wavs = []
        snrs, pesqs = [], []
        for fn, y, yw, delta, msg_bin in base_data:
            orig_rms = float(np.sqrt(np.mean(delta ** 2) + 1e-12))
            d_filt = filter_band(delta, lo, hi)
            d_matched = rms_match(orig_rms, d_filt)
            y_var = (y + d_matched).astype(np.float32)
            v_wavs.append(y_var)
            snrs.append(snr_db(y, y_var))
            try:
                pesqs.append(float(pesq_fn(SR, y, y_var, "wb")))
            except Exception:
                pass

        row = {
            "variant": v_name,
            "snr_db": round(float(np.mean(snrs)), 2),
            "clean_pesq": round(float(np.mean(pesqs)), 2),
        }
        for a_name, a_fn in freq_attacks:
            atkd = [a_fn(w) for w in v_wavs]
            acc, tpr = eval_timbre_batch(t_dec, atkd, msgs)
            row[f"{a_name}_acc"] = acc
            row[f"{a_name}_tpr"] = tpr
        part_a_rows.append(row)
        print(
            f"{v_name:22s} | SNR={row['snr_db']:5.2f}dB PESQ={row['clean_pesq']:4.2f} | "
            f"Clean={row['Clean_acc']:5.1f}% | LP4k={row['LP 4000 Hz_acc']:5.1f}% | "
            f"LP2k={row['LP 2000 Hz_acc']:5.1f}% | HP1.5k={row['HP 1500 Hz_acc']:5.1f}% | "
            f"HP3k={row['HP 3000 Hz_acc']:5.1f}% | P+25c={row['Pitch +25c_acc']:5.1f}% | "
            f"P+50c={row['Pitch +50c_acc']:5.1f}% | MP3+P50c={row['MP3+Pitch +50c_acc']:5.1f}%",
            flush=True,
        )

    # ============================================================
    # PART B: Controlled Temporal Repetition Ablation
    # ============================================================
    crop25_starts = rng.integers(0, CLIP_SAMPLES - int(1.0 * SR), size=len(base_data))
    crop10_starts = rng.integers(0, CLIP_SAMPLES - int(0.4 * SR), size=len(base_data))

    m_dense = np.ones(CLIP_SAMPLES, dtype=np.float32)
    m_interleaved = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    block = int(0.5 * SR)
    for b in range(0, CLIP_SAMPLES, 2 * block):
        m_interleaved[b:b + block] = 1.0
    m_interleaved = smooth_mask(m_interleaved)

    m_single1s = np.zeros(CLIP_SAMPLES, dtype=np.float32)
    m_single1s[int(0.5 * SR):int(1.5 * SR)] = 1.0
    m_single1s = smooth_mask(m_single1s)

    temp_variants = [
        ("Dense Frame-Level (100%)", m_dense),
        ("Interleaved Sparse (50%)", m_interleaved),
        ("Localized Single 1s Block (25%)", m_single1s),
    ]

    temp_attacks = [
        ("Clean", lambda y, idx: y),
        ("Prefix Cut 50% ([2-4s])", lambda y, idx: y[int(2.0 * SR):]),
        ("Random Crop 25% (1.0s)", lambda y, idx: y[crop25_starts[idx]:crop25_starts[idx] + int(1.0 * SR)]),
        ("Random Crop 10% (0.4s)", lambda y, idx: y[crop10_starts[idx]:crop10_starts[idx] + int(0.4 * SR)]),
        ("Time Stretch 1.05x", lambda y, idx: atk_stretch(y, 1.05)),
        ("MP3 (128k) + Crop 25%", lambda y, idx: atk_mp3(y, "128k")[crop25_starts[idx]:crop25_starts[idx] + int(1.0 * SR)]),
    ]

    print("\n=== Part B: Controlled Temporal Repetition Ablation ===", flush=True)
    part_b_rows = []
    for v_name, mask in temp_variants:
        v_wavs = []
        snrs, pesqs = [], []
        for fn, y, yw, delta, msg_bin in base_data:
            y_var = (y + delta * mask).astype(np.float32)
            v_wavs.append(y_var)
            snrs.append(snr_db(y, y_var))
            try:
                pesqs.append(float(pesq_fn(SR, y, y_var, "wb")))
            except Exception:
                pass

        row = {
            "variant": v_name,
            "active_pct": round(100.0 * float(np.mean(mask)), 1),
            "snr_db": round(float(np.mean(snrs)), 2),
            "clean_pesq": round(float(np.mean(pesqs)), 2),
        }
        for a_name, a_fn in temp_attacks:
            atkd = [a_fn(w, idx) for idx, w in enumerate(v_wavs)]
            acc, tpr = eval_timbre_batch(t_dec, atkd, msgs)
            row[f"{a_name}_acc"] = acc
            row[f"{a_name}_tpr"] = tpr
        part_b_rows.append(row)
        print(
            f"{v_name:32s} | SNR={row['snr_db']:5.2f}dB PESQ={row['clean_pesq']:4.2f} | "
            f"Clean={row['Clean_acc']:5.1f}% (TPR={row['Clean_tpr']:5.1f}%) | "
            f"Cut50%={row['Prefix Cut 50% ([2-4s])_acc']:5.1f}% (TPR={row['Prefix Cut 50% ([2-4s])_tpr']:5.1f}%) | "
            f"Crop25%={row['Random Crop 25% (1.0s)_acc']:5.1f}% | "
            f"Crop10%={row['Random Crop 10% (0.4s)_acc']:5.1f}% | "
            f"Stretch={row['Time Stretch 1.05x_acc']:5.1f}% | "
            f"MP3+Crop25%={row['MP3 (128k) + Crop 25%_acc']:5.1f}%",
            flush=True,
        )

    out_json = os.path.join(OUT_DIR, "exp2_controlled_ablation.json")
    with open(out_json, "w") as f:
        json.dump(
            {
                "spectral_energy_pct": spectral_profile,
                "part_a_spectral_coverage": part_a_rows,
                "part_b_temporal_repetition": part_b_rows,
            },
            f,
            indent=2,
        )

    for suffix, data in [("part_a_spectral", part_a_rows), ("part_b_temporal", part_b_rows)]:
        out_csv = os.path.join(OUT_DIR, f"exp2_{suffix}.csv")
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)

    print(f"\nSaved Experiment 2 results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
