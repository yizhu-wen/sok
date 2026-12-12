#!/usr/bin/env python3
"""
Experiment 1: Composite Removal Attacks, Fixed-FPR Detection Failure, and Removal-vs-Quality Tradeoff.
Evaluates six representative open-source watermarking schemes spanning both AI and traditional archetypes:
  1. Timbre (NDSS 2024): Frame-level broadband STFT + vocoder distortion layer (10-bit official ckpt)
  2. AudioSeal (ICML 2024): Localized EnCodec latent + 14 distortions (16-bit + localization detector)
  3. WavMark (arXiv 2023): Block-level 1s STFT INN + 10 distortions (16-bit payload + 16-bit sync)
  4. SilentCipher (Interspeech 2024): Frame-level 0-4kHz psychoacoustic STFT + 6 distortions (official 16k ckpt, 15-bit + end-marker)
  5. Patchwork (IEEE/ACM TASLP 2017): Traditional layer-level DCT patchwork (3-7kHz, 40-bit)
  6. FSVC (IEEE/ACM TASLP 2021): Traditional narrowband DCT+SVD desynchronization-resilient scheme (1.1-1.4kHz, 40-bit)

Dataset: 30 genuine LibriSpeech test-clean 16kHz speech clips (standardized to 2.5s), plus 30 unwatermarked negative controls.
Metrics:
  - Bit Recovery Accuracy (Acc, %)
  - Fixed-FPR Detection Rate (TPR @ FPR <= 10^-3, %)
  - Perceptual Speech Quality: Wideband PESQ (1.0-4.5) and STOI (0-1.0)
"""

from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import warnings
import yaml
import numpy as np
import soundfile as sf
import torch
import librosa
from scipy import stats as st
from scipy.signal import butter, sosfiltfilt
from scipy.fftpack import dct, idct
from numpy.linalg import svd
from pesq import pesq as pesq_fn
from pystoi import stoi as stoi_fn
import imageio_ffmpeg

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(BASE_DIR, "data", "librispeech_50")
OUT_DIR = os.path.join(BASE_DIR, "results")
TRAD_DIR = os.path.join(BASE_DIR, "traditional_wm")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, TRAD_DIR)

FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()
SR = 16000
CLIP_SEC = 2.5
CLIP_SAMPLES = int(SR * CLIP_SEC)
N_CLIPS = 30
SEED = 2026
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def binomial_fpr(k_min, n_bits):
    return sum(math.comb(n_bits, k) * (0.5 ** n_bits) for k in range(k_min, n_bits + 1))


def min_bits_for_fpr(n_bits, target_fpr=1e-3):
    for k in range(n_bits, -1, -1):
        if binomial_fpr(k, n_bits) > target_fpr:
            return min(n_bits, k + 1)
    return 0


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


def atk_pitch_shift(y, cents):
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


def atk_time_stretch(y, rate):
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


def atk_lowpass(y, cutoff_hz=4000):
    sos = butter(8, cutoff_hz / (SR / 2.0), btype="low", output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def atk_gaussian_noise(y, snr_db=25.0, seed=SEED):
    rng = np.random.default_rng(seed)
    sig_pow = np.mean(y ** 2) + 1e-12
    noise_pow = sig_pow / (10 ** (snr_db / 10.0))
    noise = rng.normal(0.0, math.sqrt(noise_pow), size=y.shape)
    return (y + noise).astype(np.float32)


def atk_cut(y, remove_ratio=0.5):
    keep = max(int(SR * 0.25), int(len(y) * (1.0 - remove_ratio)))
    return y[:keep].astype(np.float32)


def compute_quality(ref, deg):
    L = min(len(ref), len(deg))
    r, d = ref[:L].astype(np.float32), deg[:L].astype(np.float32)
    try:
        p = float(pesq_fn(SR, r, d, "wb"))
    except Exception:
        p = float("nan")
    try:
        s = float(stoi_fn(r, d, SR, extended=False))
    except Exception:
        s = float("nan")
    return p, s


def apply_attack_parallel(atk_fn, wav_list, max_workers=8):
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(atk_fn, wav_list))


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


def decode_wavmark_mps_batched(wm_model, start_bit, wav_list, msgs, shift_step=1600, batch_size=32):
    all_windows = []
    clip_ranges = []
    for y in wav_list:
        y = y.astype(np.float32)
        n_win = max(0, (len(y) - SR) // shift_step)
        pts = [i * shift_step for i in range(max(1, n_win))] if len(y) >= SR else []
        start_idx = len(all_windows)
        for p in pts:
            all_windows.append(y[p:p + SR])
        clip_ranges.append((start_idx, len(all_windows)))

    if len(all_windows) == 0:
        return 0.0, 0.0

    all_bits = np.empty((len(all_windows), 32), dtype=np.int32)
    with torch.no_grad():
        for i in range(0, len(all_windows), batch_size):
            batch = np.stack(all_windows[i:i + batch_size], axis=0)
            sig = torch.tensor(batch, dtype=torch.float32, device=DEVICE)
            bits = (wm_model.decode(sig) >= 0.5).int().cpu().numpy()
            all_bits[i:i + len(batch)] = bits

    accs, tprs = [], []
    for (s, e), msg_true in zip(clip_ranges, msgs):
        matched = []
        for idx in range(s, e):
            b = all_bits[idx]
            if np.array_equal(b[:16], start_bit):
                matched.append(b[16:])
        if not matched:
            accs.append(0.0)
            tprs.append(0.0)
        else:
            mean_payload = (np.mean(matched, axis=0) >= 0.5).astype(int)
            n_ok = int((mean_payload == msg_true).sum())
            accs.append(n_ok / 16.0)
            tprs.append(1.0 if n_ok >= 13 else 0.0)
    return round(100.0 * float(np.mean(accs)), 1), round(100.0 * float(np.mean(tprs)), 1)


def sc16_encode(sc_model, y, bits15):
    """Official SilentCipher 16kHz checkpoint (eval mode) encoding 15 binary bits + 1 end-marker token."""
    orig_p = float(np.mean(y ** 2)) + 1e-12
    yn = y * math.sqrt(sc_model.average_energy_VCTK / orig_p)
    yt = torch.tensor(yn, dtype=torch.float32, device=DEVICE).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        carrier, phase = sc_model.stft.transform(yt.squeeze(1))
        carrier, phase = carrier[:, None], phase[:, None]
        msgs, _ = sc_model.letters_encoding(carrier.shape[3], [bits15])
        msg_enc = sc_model.enc_c.transform_message(torch.tensor(msgs[None], dtype=torch.float32, device=DEVICE))
        carrier_enc = sc_model.enc_c(carrier)
        merged = torch.cat((carrier_enc, carrier.repeat(1, 32, 1, 1), msg_enc.repeat(1, 32, 1, 1)), dim=1)
        mi = sc_model.dec_c(merged, sc_model.config.message_sdr)
        mi = mi * (torch.mean(carrier ** 2, dim=(2, 3), keepdim=True) ** 0.5)
        cr = torch.nn.functional.relu(-mi + carrier)
        sc_model.stft.num_samples = yt.shape[2]
        yw = sc_model.stft.inverse(cr.squeeze(1), phase.squeeze(1)).cpu().numpy()[0, 0] * math.sqrt(orig_p / sc_model.average_energy_VCTK)
    return yw[:len(y)].astype(np.float32)


def sc16_decode_batched(sc_model, wav_list, msgs, k_thr=14):
    """Batched MPS decoding using SilentCipher's exact mode + end-marker decision rule (eval mode)."""
    L = min(len(w) for w in wav_list)
    normed = []
    for w in wav_list:
        w = w[:L].astype(np.float32)
        p = float(np.mean(w ** 2)) + 1e-12
        normed.append(w * math.sqrt(sc_model.average_energy_VCTK / p))
    batch_t = torch.tensor(np.stack(normed, axis=0), dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        c, _ = sc_model.stft.transform(batch_t)
        preds = torch.argmax(sc_model.dec_m[0](c[:, None])[:, 0], dim=1).cpu().numpy()

    accs, tprs = [], []
    for pred, msg_true in zip(preds, msgs):
        n_blocks = len(pred) // 16
        if n_blocks == 0:
            accs.append(0.0)
            tprs.append(0.0)
            continue
        p2 = pred[:n_blocks * 16].reshape(-1, 16)
        mode = st.mode(p2, keepdims=False).mode
        zeros = np.nonzero(mode == 0)[0]
        if len(zeros) == 0:
            accs.append(0.0)
            tprs.append(0.0)
            continue
        end_char = int(np.min(zeros))
        if end_char == 15:
            ord_vals = mode[:15]
        else:
            ord_vals = np.concatenate([mode[end_char + 1:], mode[:end_char]], axis=0)
        dec = ord_vals - 1
        n_ok = int((dec == msg_true).sum())
        accs.append(n_ok / 15.0)
        tprs.append(1.0 if n_ok >= k_thr else 0.0)
    return round(100.0 * float(np.mean(accs)), 1), round(100.0 * float(np.mean(tprs)), 1)


def fsvc_embed(sig, bits, sr=16000, alpha=3.0):
    g1 = 0.136 * sr / 44100.0
    g2 = 0.181 * sr / 44100.0
    frames = np.array_split(sig.astype(np.float64), len(bits))
    out = []
    for i, fr in enumerate(frames):
        x1, x2 = np.array_split(fr, 2)
        X1 = dct(x1, type=2, norm="ortho")
        X2 = dct(x2, type=2, norm="ortho")
        low, high = int(g1 * len(fr)), int(g2 * len(fr) + 1)
        u1, s1, v1 = svd(X1[low:high, None], full_matrices=False)
        u2, s2, v2 = svd(X2[low:high, None], full_matrices=False)
        l1, l2 = float(s1[0]), float(s2[0])
        if bits[i] == 0:
            if l1 / (l2 + 1e-12) > 1.0 / (1.0 + alpha):
                l1 = (l1 + l2 * (1.0 + alpha)) / (alpha ** 2 + 2 * alpha + 2)
                l2 = (1.0 + alpha) * l1
        else:
            if l1 / (l2 + 1e-12) < 1.0 + alpha:
                l2 = (l2 + l1 * (1.0 + alpha)) / (alpha ** 2 + 2 * alpha + 2)
                l1 = (1.0 + alpha) * l2
        X1[low:high] = np.squeeze(u1 @ np.diag([l1]) @ v1)
        X2[low:high] = np.squeeze(u2 @ np.diag([l2]) @ v2)
        out.append(np.concatenate([idct(X1, type=2, norm="ortho"), idct(X2, type=2, norm="ortho")]))
    return np.concatenate(out).astype(np.float32)


def fsvc_detect(sig, nbits=40, sr=16000):
    g1 = 0.136 * sr / 44100.0
    g2 = 0.181 * sr / 44100.0
    frames = np.array_split(sig.astype(np.float64), nbits)
    bits = []
    for fr in frames:
        x1, x2 = np.array_split(fr, 2)
        X1 = dct(x1, type=2, norm="ortho")
        X2 = dct(x2, type=2, norm="ortho")
        low, high = int(g1 * len(fr)), int(g2 * len(fr) + 1)
        _, s1, _ = svd(X1[low:high, None], full_matrices=False)
        _, s2, _ = svd(X2[low:high, None], full_matrices=False)
        bits.append(0 if s1[0] / (s2[0] + 1e-12) < 1.0 else 1)
    return np.array(bits, dtype=int)


def main():
    t_start = time.time()

    files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith(".wav")])
    clips = []
    for fn in files:
        y, sr = sf.read(os.path.join(DATA_DIR, fn))
        if sr != SR:
            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        if len(y) >= CLIP_SAMPLES:
            clips.append((fn, y[:CLIP_SAMPLES].astype(np.float32)))
        if len(clips) >= N_CLIPS:
            break
    print(f"Loaded {len(clips)} LibriSpeech test-clean clips ({CLIP_SEC}s @ 16kHz).", flush=True)

    print(f"Loading 6 schemes on {DEVICE}...", flush=True)
    t_enc, t_dec, t_bits = load_timbre()
    import audioseal
    as_gen = audioseal.AudioSeal.load_generator("audioseal_wm_16bits").eval()
    as_det = audioseal.AudioSeal.load_detector("audioseal_detector_16bits").eval()
    import wavmark
    wm_model = wavmark.load_model().to(DEVICE).eval()
    wm_start_bit = np.array(wavmark.wm_add_util.fix_pattern[0:16], dtype=np.int32)
    import silentcipher
    sc_model = silentcipher.get_model(model_type="16k", device="cpu")
    sc_model.enc_c = sc_model.enc_c.to(DEVICE).eval()
    sc_model.dec_c = sc_model.dec_c.to(DEVICE).eval()
    sc_model.dec_m = [m.to(DEVICE).eval() for m in sc_model.dec_m]
    sc_model.stft = sc_model.stft.to(DEVICE).eval()
    sc_model.device = DEVICE
    import patchwork_multylayer_watermarking as pw_mod
    pw_mod.sr = SR

    t_k_thr = min_bits_for_fpr(t_bits, 1e-3)
    as_k_thr = min_bits_for_fpr(16, 1e-3)
    sc_k_thr = min_bits_for_fpr(15, 1e-3)
    pw_k_thr = min_bits_for_fpr(40, 1e-3)
    fv_k_thr = min_bits_for_fpr(40, 1e-3)
    print(
        f"Fixed-FPR (<=1e-3) thresholds:\n"
        f"  Timbre       : {t_k_thr}/{t_bits} (FPR={binomial_fpr(t_k_thr, t_bits):.2e})\n"
        f"  AudioSeal    : prob>=0.5 & {as_k_thr}/16 (FPR={binomial_fpr(as_k_thr, 16):.2e})\n"
        f"  WavMark      : 16/16 sync & >=13/16 payload (FPR<1e-6)\n"
        f"  SilentCipher : status=True & {sc_k_thr}/15 (FPR<={binomial_fpr(sc_k_thr, 15):.2e})\n"
        f"  Patchwork    : {pw_k_thr}/40 (FPR={binomial_fpr(pw_k_thr, 40):.2e})\n"
        f"  FSVC         : {fv_k_thr}/40 (FPR={binomial_fpr(fv_k_thr, 40):.2e})",
        flush=True,
    )

    # Seed right before embedding for full determinism across all 6 schemes
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    rng_ext = np.random.default_rng(SEED + 1000)

    embedded = {k: [] for k in ["Timbre", "AudioSeal", "WavMark", "SilentCipher", "Patchwork", "FSVC"]}
    for fn, y in clips:
        x = torch.tensor(y, dtype=torch.float32).unsqueeze(0).unsqueeze(0)

        m_t = torch.randint(0, 2, (1, 1, t_bits)).float() * 2 - 1
        with torch.no_grad():
            xw_t, _ = t_enc.test_forward(x, m_t)
        yw_t = xw_t[0, 0].numpy()[:CLIP_SAMPLES].astype(np.float32)
        embedded["Timbre"].append((fn, y, yw_t, (m_t[0, 0].numpy() >= 0).astype(int)))

        m_as = torch.randint(0, 2, (1, 16))
        with torch.no_grad():
            xw_as = as_gen(x, sample_rate=SR, message=m_as)
        yw_as = xw_as[0, 0].numpy()[:CLIP_SAMPLES].astype(np.float32)
        embedded["AudioSeal"].append((fn, y, yw_as, m_as[0].numpy().astype(int)))

        m_wm = rng.integers(0, 2, size=16)
        yw_wm, _ = wavmark.encode_watermark(wm_model, y, m_wm, show_progress=False)
        embedded["WavMark"].append((fn, y, yw_wm.astype(np.float32), m_wm.astype(int)))

    for fn, y in clips:
        m_sc = rng_ext.integers(0, 2, size=15).astype(int)
        yw_sc = sc16_encode(sc_model, y, m_sc.tolist())
        embedded["SilentCipher"].append((fn, y, yw_sc, m_sc))

        m_pw = rng_ext.integers(0, 2, size=40).astype(int)
        yw_pw = pw_mod.patchwork_multilayer_watermark_embedding(y.astype(np.float64), m_pw, sr=SR).astype(np.float32)
        embedded["Patchwork"].append((fn, y, yw_pw, m_pw))

        m_fv = rng_ext.integers(0, 2, size=40).astype(int)
        yw_fv = fsvc_embed(y, m_fv, sr=SR)
        embedded["FSVC"].append((fn, y, yw_fv, m_fv))

    # Empirical negative-control FPR verification on all 30 unwatermarked clips
    neg_fp = {}
    xt_neg = torch.tensor(np.stack([y for _, y in clips], axis=0), dtype=torch.float32, device=DEVICE).unsqueeze(1)
    with torch.no_grad():
        t_neg_out = t_dec.test_forward(xt_neg)[:, 0, :].cpu().numpy()
    neg_fp["Timbre"] = sum(int(((pred >= 0).astype(int) == embedded["Timbre"][i][3]).sum()) >= t_k_thr for i, pred in enumerate(t_neg_out))

    as_neg_fp = 0
    for i, (_, y) in enumerate(clips):
        with torch.no_grad():
            prob, dec_msg = as_det.detect_watermark(torch.tensor(y, dtype=torch.float32).unsqueeze(0).unsqueeze(0), sample_rate=SR)
        if float(prob.item()) >= 0.5 and int((dec_msg[0].numpy().astype(int) == embedded["AudioSeal"][i][3]).sum()) >= as_k_thr:
            as_neg_fp += 1
    neg_fp["AudioSeal"] = as_neg_fp

    _, wm_neg_tpr = decode_wavmark_mps_batched(wm_model, wm_start_bit, [y for _, y in clips], [e[3] for e in embedded["WavMark"]])
    neg_fp["WavMark"] = int(round(wm_neg_tpr / 100.0 * N_CLIPS))

    _, sc_neg_tpr = sc16_decode_batched(sc_model, [y for _, y in clips], [e[3] for e in embedded["SilentCipher"]], k_thr=sc_k_thr)
    neg_fp["SilentCipher"] = int(round(sc_neg_tpr / 100.0 * N_CLIPS))

    neg_fp["Patchwork"] = sum(
        int((pw_mod.patchwork_multilayer_watermark_detection(y.astype(np.float64), watermark_length=40) == embedded["Patchwork"][i][3]).sum()) >= pw_k_thr
        for i, (_, y) in enumerate(clips)
    )
    neg_fp["FSVC"] = sum(
        int((fsvc_detect(y, nbits=40, sr=SR) == embedded["FSVC"][i][3]).sum()) >= fv_k_thr
        for i, (_, y) in enumerate(clips)
    )
    print(f"Empirical Negative-Control False Positives (out of {N_CLIPS} unwatermarked clips): {neg_fp}", flush=True)
    print(f"Embedded all {len(clips)} clips across 6 models in {time.time() - t_start:.1f}s.", flush=True)

    attacks = [
        ("Clean (No Attack)", "Baseline", lambda y: y),
        ("MP3 (128 kbps)", "Single", lambda y: atk_mp3(y, "128k")),
        ("Pitch (+12.5 cents)", "Single", lambda y: atk_pitch_shift(y, 12.5)),
        ("Pitch (+25 cents)", "Single", lambda y: atk_pitch_shift(y, 25.0)),
        ("Pitch (+50 cents)", "Single", lambda y: atk_pitch_shift(y, 50.0)),
        ("Time Stretch (1.05x)", "Single", lambda y: atk_time_stretch(y, 1.05)),
        ("Low-Pass (4000 Hz)", "Single", lambda y: atk_lowpass(y, 4000)),
        ("Audio Cutting (50%)", "Single", lambda y: atk_cut(y, 0.5)),
        ("MP3 (128k) + Pitch (+12.5c)", "Composite", lambda y: atk_pitch_shift(atk_mp3(y, "128k"), 12.5)),
        ("MP3 (128k) + Pitch (+25c)", "Composite", lambda y: atk_pitch_shift(atk_mp3(y, "128k"), 25.0)),
        ("MP3 (128k) + Pitch (+50c)", "Composite", lambda y: atk_pitch_shift(atk_mp3(y, "128k"), 50.0)),
        ("MP3 (128k) + Time Stretch (1.05x)", "Composite", lambda y: atk_time_stretch(atk_mp3(y, "128k"), 1.05)),
        ("MP3 (128k) + Low-Pass (4000 Hz)", "Composite", lambda y: atk_lowpass(atk_mp3(y, "128k"), 4000)),
        ("Gaussian (25 dB) + Pitch (+25c)", "Composite", lambda y: atk_pitch_shift(atk_gaussian_noise(y, 25.0, SEED), 25.0)),
        ("Cutting (50%) + MP3 (128k)", "Composite", lambda y: atk_mp3(atk_cut(y, 0.5), "128k")),
        ("MP3 (128k) + Pitch (+25c) + Stretch (1.05x)", "Composite-3", lambda y: atk_time_stretch(atk_pitch_shift(atk_mp3(y, "128k"), 25.0), 1.05)),
    ]

    rows = []
    for atk_name, atk_cat, atk_fn in attacks:
        t0 = time.time()
        res_row = {"attack": atk_name, "category": atk_cat}
        pesq_vals, stoi_vals = [], []
        is_len_changing = ("Stretch" in atk_name) or ("Cutting" in atk_name)

        # 1. Timbre (parallel attack + batched MPS decode)
        t_atkd = apply_attack_parallel(atk_fn, [e[2] for e in embedded["Timbre"]])
        t_msgs = [e[3] for e in embedded["Timbre"]]
        if not is_len_changing:
            for (_, y_clean, _, _), ya in zip(embedded["Timbre"], t_atkd):
                p, s = compute_quality(y_clean, ya)
                if not math.isnan(p):
                    pesq_vals.append(p)
                if not math.isnan(s):
                    stoi_vals.append(s)
        L_t = min(len(w) for w in t_atkd)
        xt_b = torch.tensor(np.stack([w[:L_t] for w in t_atkd], axis=0), dtype=torch.float32, device=DEVICE).unsqueeze(1)
        with torch.no_grad():
            t_out = t_dec.test_forward(xt_b)[:, 0, :].cpu().numpy()
        t_accs, t_tprs = [], []
        for pred_raw, msg_true in zip(t_out, t_msgs):
            n_ok = int(((pred_raw >= 0).astype(int) == msg_true).sum())
            t_accs.append(n_ok / t_bits)
            t_tprs.append(1.0 if n_ok >= t_k_thr else 0.0)
        res_row["Timbre_acc"] = round(100.0 * float(np.mean(t_accs)), 1)
        res_row["Timbre_tpr_fpr1e3"] = round(100.0 * float(np.mean(t_tprs)), 1)

        # 2. AudioSeal
        as_atkd = apply_attack_parallel(atk_fn, [e[2] for e in embedded["AudioSeal"]])
        as_accs, as_tprs, as_det_tprs = [], [], []
        for ya, (_, _, _, msg_true) in zip(as_atkd, embedded["AudioSeal"]):
            xt = torch.tensor(ya, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            with torch.no_grad():
                prob, dec_msg = as_det.detect_watermark(xt, sample_rate=SR)
            p_val = float(prob.item()) if torch.is_tensor(prob) else float(prob)
            pred = dec_msg[0].numpy().astype(int)
            n_ok = int((pred == msg_true).sum())
            as_accs.append(n_ok / 16.0)
            as_det_tprs.append(1.0 if p_val >= 0.5 else 0.0)
            as_tprs.append(1.0 if (p_val >= 0.5 and n_ok >= as_k_thr) else 0.0)
        res_row["AudioSeal_acc"] = round(100.0 * float(np.mean(as_accs)), 1)
        res_row["AudioSeal_det_tpr"] = round(100.0 * float(np.mean(as_det_tprs)), 1)
        res_row["AudioSeal_tpr_fpr1e3"] = round(100.0 * float(np.mean(as_tprs)), 1)

        # 3. WavMark (parallel attack + batched MPS decode)
        wm_wavs = apply_attack_parallel(atk_fn, [e[2] for e in embedded["WavMark"]])
        wm_msgs = [e[3] for e in embedded["WavMark"]]
        wm_acc, wm_tpr = decode_wavmark_mps_batched(wm_model, wm_start_bit, wm_wavs, wm_msgs, shift_step=1600, batch_size=32)
        res_row["WavMark_acc"] = wm_acc
        res_row["WavMark_tpr_fpr1e3"] = wm_tpr

        # 4. SilentCipher-16k (parallel attack + batched MPS eval decode)
        sc_wavs = apply_attack_parallel(atk_fn, [e[2] for e in embedded["SilentCipher"]])
        sc_msgs = [e[3] for e in embedded["SilentCipher"]]
        sc_acc, sc_tpr = sc16_decode_batched(sc_model, sc_wavs, sc_msgs, k_thr=sc_k_thr)
        res_row["SilentCipher_acc"] = sc_acc
        res_row["SilentCipher_tpr_fpr1e3"] = sc_tpr

        # 5. Patchwork (40-bit)
        pw_wavs = apply_attack_parallel(atk_fn, [e[2] for e in embedded["Patchwork"]])
        pw_accs, pw_tprs = [], []
        for ya, (_, _, _, msg_true) in zip(pw_wavs, embedded["Patchwork"]):
            dec = pw_mod.patchwork_multilayer_watermark_detection(ya.astype(np.float64), watermark_length=40)
            n_ok = int((dec == msg_true).sum())
            pw_accs.append(n_ok / 40.0)
            pw_tprs.append(1.0 if n_ok >= pw_k_thr else 0.0)
        res_row["Patchwork_acc"] = round(100.0 * float(np.mean(pw_accs)), 1)
        res_row["Patchwork_tpr_fpr1e3"] = round(100.0 * float(np.mean(pw_tprs)), 1)

        # 6. FSVC (40-bit)
        fv_wavs = apply_attack_parallel(atk_fn, [e[2] for e in embedded["FSVC"]])
        fv_accs, fv_tprs = [], []
        for ya, (_, _, _, msg_true) in zip(fv_wavs, embedded["FSVC"]):
            dec = fsvc_detect(ya, nbits=40, sr=SR)
            n_ok = int((dec == msg_true).sum())
            fv_accs.append(n_ok / 40.0)
            fv_tprs.append(1.0 if n_ok >= fv_k_thr else 0.0)
        res_row["FSVC_acc"] = round(100.0 * float(np.mean(fv_accs)), 1)
        res_row["FSVC_tpr_fpr1e3"] = round(100.0 * float(np.mean(fv_tprs)), 1)

        res_row["pesq"] = round(float(np.mean(pesq_vals)), 2) if pesq_vals else None
        res_row["stoi"] = round(float(np.mean(stoi_vals)), 3) if stoi_vals else None
        rows.append(res_row)
        print(
            f"[{atk_cat:11s}] {atk_name:42s} ({time.time()-t0:4.1f}s) | "
            f"Tm={res_row['Timbre_acc']:5.1f}/{res_row['Timbre_tpr_fpr1e3']:5.1f} | "
            f"AS={res_row['AudioSeal_acc']:5.1f}/{res_row['AudioSeal_tpr_fpr1e3']:5.1f} | "
            f"WM={res_row['WavMark_acc']:5.1f}/{res_row['WavMark_tpr_fpr1e3']:5.1f} | "
            f"SC={res_row['SilentCipher_acc']:5.1f}/{res_row['SilentCipher_tpr_fpr1e3']:5.1f} | "
            f"PW={res_row['Patchwork_acc']:5.1f}/{res_row['Patchwork_tpr_fpr1e3']:5.1f} | "
            f"FV={res_row['FSVC_acc']:5.1f}/{res_row['FSVC_tpr_fpr1e3']:5.1f}",
            flush=True,
        )

    out_json = os.path.join(OUT_DIR, "exp1_composite_attacks.json")
    out_csv = os.path.join(OUT_DIR, "exp1_composite_attacks.csv")
    with open(out_json, "w") as f:
        json.dump({"negative_control_fp": neg_fp, "n_clips": N_CLIPS, "results": rows}, f, indent=2)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved 6-model Experiment 1 results to {out_csv} (total {time.time() - t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
