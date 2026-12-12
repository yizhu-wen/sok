# Module 3 — Composite Attacks, Nominal-FPR Detection, and Controlled Ablation

Code and raw outputs for Section 7.3 of the paper (Table 6 and Table 7).
Both experiments run on 30 LibriSpeech `test-clean` clips at 16 kHz
(`data/librispeech_50/`, speaker 6930; LibriSpeech is CC BY 4.0).

| Experiment | Script | Paper | Raw outputs |
| --- | --- | --- | --- |
| Composite attacks + nominal target-FPR (≤ 10⁻³) detection on 6 baselines | `exp1_composite_attacks.py` | Section 7.3.1, Table 6 | `results/exp1_composite_attacks.{csv,json}` |
| Controlled residual ablation on pretrained Timbre | `exp2_controlled_ablation.py` | Section 7.3.2, Table 7 | `results/exp2_controlled_ablation.json`, `results/exp2_part_a_spectral.csv`, `results/exp2_part_b_temporal.csv` |

## Experiment 1: composite attacks and nominal-FPR detection

Six baselines (Timbre, AudioSeal, WavMark, SilentCipher, Patchwork, FSVC)
embed into 30 clips of 2.5 s. Each watermarked clip goes through 7 single
attacks (MP3 128 kbps, pitch shift +12.5/+25/+50 cents, time stretch 1.05×,
low-pass 4 kHz, 50 % cutting) and 8 composite chains (MP3 followed by pitch,
stretch or low-pass; noise + pitch; cutting + MP3; MP3 + pitch + stretch).

For every (scheme, attack) pair the script reports mean bit recovery
accuracy and the detection rate at a nominal target false-positive rate of at most
10⁻³. The bit thresholds come from the binomial FPR formula under an independent fair-bit null for each
scheme's payload length. The 30 unwatermarked clips act as small-sample negative controls
(the `negative_control_fp` field in the JSON); none of them is detected.
PESQ and STOI of each attacked clip against the clean clip are reported
alongside.

## Experiment 2: controlled ablation on Timbre

The pretrained Timbre encoder, decoder, 10-bit payload and 30 clips of 4.0 s
are held fixed; only the watermark residual is reshaped, always scaled back
to the native residual energy (SNR = 22.07 dB).

- **Part A, spectral coverage.** The residual is band-limited to full band
  (0–8 kHz), 0–4 kHz, 1–8 kHz, 1–4 kHz or 4–8 kHz, then attacked with
  low-pass, high-pass, pitch shift and MP3 + pitch.
- **Part B, temporal repetition.** The residual is kept on 100 % of the
  frames, on alternating frames (50 %), or on one 1-s block (25 %), then
  attacked with cutting, cropping, time stretch and MP3 + crop.

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python exp1_composite_attacks.py     # writes results/exp1_*
python exp2_controlled_ablation.py   # writes results/exp2_*
```

Timbre is loaded from the vendored copy in `../repos/TimbreWatermarking/`;
Patchwork and FSVC come from `traditional_wm/` (MIT, upstream
<https://github.com/kosta-pmf/audio-watermarking>); AudioSeal, WavMark and
SilentCipher are pip packages. The released results were produced with
Python 3.11 and the versions pinned in `requirements.txt`.
