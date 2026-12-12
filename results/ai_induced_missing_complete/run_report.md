# AI-induced removal attacks for RobustDNN and AWARE — run report

Run date: 2026-12-06; AWARE adaptive TTS rerun on the full training split 2026-12-06/07.
Repository branch `demo` at `36d7091` (working tree modified, nothing committed).
All numbers below are computed from decoded `.wav` files on disk; the per-clip rows are in `per_clip_logs/`.

**Revision (2026-12-07).** The six AWARE adaptive TTS settings (Tacotron2 / Fastspeech2 ×
G-Lim / H-GAN / H-GAN*) were redone with models fine-tuned on the full 12,600-clip watermarked
training split, with the same epochs as RobustDNN, so both watermarks now follow one protocol.
The first AWARE run (2,000-clip subset) is archived unchanged in
`results/ai_induced_missing_complete_aware2k_backup/` and compared in section 1.3. All RobustDNN
numbers and the AWARE VC / zero-shot YourTTS numbers are identical to the first report (checked against the archived JSON and CSV).

## 1. Results

All 24 settings (12 per watermark) are complete with 500 test clips each
(`ai_distortions_code/tts/YourTTS/ljs_audio_text_test_filelist.txt`).

### 1.1 RobustDNN (`dnn_watermark`, 512-bit payload `message_pool.npy[0]`)

| Setting | Acc mean ± std | Detected (k ≥ 292/512) | ViSQOL | SECS | Acc of non-watermarked audio after the same attack | Detected, non-watermarked |
|---|---|---|---|---|---|---|
| WM only (no attack) | 0.9820 ± 0.0650 | 0.996 | 4.89 | 0.997 | 0.5859 (clean LJSpeech) | 0.466 |
| AdaIn-VC | 0.5984 ± 0.1158 | 0.518 | 3.72 | 0.840 | 0.5750 | 0.442 |
| FragmentVC | 0.5898 ± 0.1081 | 0.518 | 2.97 | 0.755 | 0.5896 | 0.506 |
| MediumVC | 0.6245 ± 0.1127 | 0.632 | 2.57 | 0.682 | 0.5788 | 0.448 |
| YourTTS VC | 0.6305 ± 0.1245 | 0.612 | 3.90 | 0.908 | 0.5984 | 0.526 |
| RVC | 0.5889 ± 0.1056 | 0.480 | 4.00 | 0.947 | 0.5878 | 0.474 |
| Tacotron2 G-Lim | 0.5453 ± 0.0632 | 0.274 | 1.85 | 0.713 | 0.5448 | 0.266 |
| Tacotron2 H-GAN | 0.6083 ± 0.1087 | 0.576 | 2.73 | 0.876 | 0.6176 | 0.598 |
| Tacotron2 H-GAN* | 0.5879 ± 0.0993 | 0.502 | 2.80 | 0.884 | 0.6058 | 0.548 |
| Fastspeech2 G-Lim | 0.5463 ± 0.0670 | 0.286 | 1.99 | 0.703 | 0.5416 | 0.270 |
| Fastspeech2 H-GAN | 0.6108 ± 0.1080 | 0.608 | 2.97 | 0.888 | 0.6023 | 0.548 |
| Fastspeech2 H-GAN* | 0.5987 ± 0.1040 | 0.542 | 3.06 | 0.896 | 0.6032 | 0.540 |
| YourTTS (TTS) | 0.5960 ± 0.1034 | 0.512 | 2.28 | 0.832 | 0.6053 | 0.556 |

**How to read this table.** The released RobustDNN detector does not return chance-level bits on
unwatermarked audio (section 4.1): clean LJSpeech decodes at 0.586 on average and 46.6 % of clean
clips cross the k ≥ 292 threshold. The last two columns are that baseline measured after each
attack, on attack outputs that never contained the RobustDNN watermark (section 3.4). Post-attack
accuracy is at this baseline in every setting — the watermark is removed by all 12 attacks. The
"Detected" column is therefore **not** a true-positive rate that can be quoted at FPR 8.38e-4;
it is indistinguishable from the detector's false-positive rate. Small residuals above the
baseline exist for MediumVC (+0.046), YourTTS VC (+0.032) and AdaIn-VC (+0.023).

### 1.2 AWARE (20-bit payload)

| Setting | Acc mean ± std | Detected (k ≥ 18/20) | ViSQOL | SECS | Acc of non-watermarked audio after the same attack | Detected, non-watermarked |
|---|---|---|---|---|---|---|
| WM only (no attack) | 1.0000 ± 0.0000 | 1.000 | 4.84 | 0.990 | 0.5471 (clean LJSpeech) | 0.000 |
| AdaIn-VC | 0.6055 ± 0.0867 | 0.000 | 3.76 | 0.841 | 0.5627 | 0.000 |
| FragmentVC | 0.5611 ± 0.0943 | 0.000 | 2.97 | 0.751 | 0.5571 | 0.000 |
| MediumVC | 0.5435 ± 0.0874 | 0.000 | 2.59 | 0.683 | 0.5449 | 0.000 |
| YourTTS VC | 0.5974 ± 0.0833 | 0.000 | 3.93 | 0.908 | 0.5694 | 0.000 |
| RVC | 0.5522 ± 0.0810 | 0.000 | 4.00 | 0.946 | 0.5454 | 0.000 |
| Tacotron2 G-Lim | 0.6198 ± 0.0897 | 0.000 | 1.85 | 0.702 | 0.5626 | 0.000 |
| Tacotron2 H-GAN | 0.5814 ± 0.0853 | 0.000 | 2.75 | 0.868 | 0.5485 | 0.000 |
| Tacotron2 H-GAN* | 0.5940 ± 0.0846 | 0.000 | 2.81 | 0.875 | 0.5356 | 0.000 |
| Fastspeech2 G-Lim | 0.6596 ± 0.0846 | 0.002 (1 clip) | 1.84 | 0.654 | 0.5652 | 0.000 |
| Fastspeech2 H-GAN | 0.6027 ± 0.0793 | 0.000 | 2.90 | 0.879 | 0.5562 | 0.000 |
| Fastspeech2 H-GAN* | 0.6130 ± 0.0845 | 0.002 (1 clip) | 2.99 | 0.882 | 0.5400 | 0.000 |
| YourTTS (TTS) | 0.5622 ± 0.0804 | 0.000 | 2.29 | 0.835 | 0.5570 | 0.000 |

The six adaptive TTS rows are from models fine-tuned on the full 12,600-clip watermarked split
(final checkpoints). AWARE is not detectable after any attack (at most 1 of 500 clips reaches
18/20 bits). Its mean bit accuracy is, however, measurably above the no-watermark baseline after
the adaptive TTS attacks (Fastspeech2 G-Lim +0.094, Fastspeech2 H-GAN* +0.073, Tacotron2 H-GAN*
+0.058, Tacotron2 G-Lim +0.057, Fastspeech2 H-GAN +0.046, Tacotron2 H-GAN +0.033) and after
AdaIn-VC (+0.043) and YourTTS VC (+0.028). With 500 clips per cell (std ≈ 0.09, standard error
≈ 0.004–0.006) these differences are far outside noise; FragmentVC, MediumVC, RVC and zero-shot
YourTTS are at baseline. In other words: fine-tuning a TTS model on AWARE-watermarked audio
carries over a weak trace of the payload, but not enough to detect an individual clip.

### 1.3 AWARE adaptive TTS: full 12,600-clip split vs the earlier 2,000-clip subset

Both runs use the same number of gradient steps (Tacotron2 3,900, FastSpeech2 15,600, HiFi-GAN
19,700); the subset run reached them with more epochs over fewer clips. Same 500 test sentences,
so the accuracy difference is paired per sentence (95 % CI in brackets).

| Setting | Acc, 2,000 clips | Acc, 12,600 clips | Paired difference (full − subset) | Above no-watermark baseline | Clips detected (of 500) | ViSQOL | SECS |
|---|---|---|---|---|---|---|---|
| Tacotron2 G-Lim | 0.6137 | 0.6198 | +0.0061 [−0.0047, +0.0169] | +0.051 → +0.057 | 0 → 0 | 1.85 → 1.85 | 0.702 → 0.702 |
| Tacotron2 H-GAN | 0.5731 | 0.5814 | +0.0083 [−0.0011, +0.0177] | +0.025 → +0.033 | 0 → 0 | 2.74 → 2.75 | 0.868 → 0.868 |
| Tacotron2 H-GAN* | 0.5969 | 0.5940 | −0.0029 [−0.0122, +0.0064] | +0.061 → +0.058 | 0 → 0 | 2.80 → 2.81 | 0.875 → 0.875 |
| Fastspeech2 G-Lim | 0.6782 | 0.6596 | −0.0186 [−0.0284, −0.0088] | +0.113 → +0.094 | 3 → 1 | 1.78 → 1.84 | 0.666 → 0.654 |
| Fastspeech2 H-GAN | 0.6043 | 0.6027 | −0.0016 [−0.0117, +0.0085] | +0.048 → +0.046 | 0 → 0 | 2.81 → 2.90 | 0.877 → 0.879 |
| Fastspeech2 H-GAN* | 0.6269 | 0.6130 | −0.0139 [−0.0241, −0.0037] | +0.087 → +0.073 | 1 → 1 | 2.90 → 2.99 | 0.884 → 0.882 |

The conclusion does not change with 6.3× more watermarked training audio: no setting becomes
detectable, and the above-baseline trace does not grow. Tacotron2 is unchanged within the
confidence interval in all three settings. FastSpeech2 is unchanged with the released vocoder and
slightly *lower* on the full split for G-Lim and H-GAN* (−0.019 and −0.014) — the subset model saw
each clip 6.3× more often. FastSpeech2 ViSQOL is 0.06–0.09 higher on the full split; Tacotron2
ViSQOL and all SECS values differ by at most 0.012.

### 1.4 FastSpeech2 checkpoint choice: final vs best validation mel loss

On the full split the FastSpeech2 validation mel loss is again lowest after the first epoch
(0.453, step 390) and rises to 0.494 at the final step 15,600 (section 3.3), so both checkpoints
were synthesised and evaluated (500 clips each; the vocoders are the same).

| Setting | Acc (final / best-val) | Paired difference (best-val − final) | Clips detected | ViSQOL (final / best-val) | SECS (final / best-val) | Spreadsheet range, 8 methods (ViSQOL; SECS) |
|---|---|---|---|---|---|---|
| Fastspeech2 G-Lim | 0.6596 / 0.6220 | −0.0376 [−0.0475, −0.0277] | 1 / 0 | 1.84 / 2.16 | 0.654 / 0.693 | 1.77–1.85; 0.704–0.716 |
| Fastspeech2 H-GAN | 0.6027 / 0.5785 | −0.0242 [−0.0338, −0.0146] | 0 / 0 | 2.90 / 3.31 | 0.879 / 0.883 | 2.62–2.76; 0.880–0.896 |
| Fastspeech2 H-GAN* | 0.6130 / 0.5995 | −0.0135 [−0.0232, −0.0038] | 1 / 1 | 2.99 / 3.42 | 0.882 / 0.886 | 2.71–2.79; 0.896–0.940 |

The **final checkpoint is reported as primary**. Its quality is the closer of the two to the
spreadsheet: ViSQOL is in range for G-Lim and 0.14 / 0.20 above it for H-GAN / H-GAN*, where the
best-val checkpoint is 0.31–0.63 above; SECS is within 0.02 of the range for H-GAN and H-GAN*
under both checkpoints. The one cell where the final checkpoint does not match is G-Lim SECS
(0.654, 0.050 below the range; best-val 0.693, 0.011 below). The final checkpoint is also the
conservative choice for a removal claim, because it retains more of the watermark trace
(+0.014 to +0.038 accuracy). Neither checkpoint makes AWARE detectable. The best-val numbers are
in the JSON under `AWARE._fastspeech2_best_val_checkpoint` and in
`per_clip_logs/aware__fastspeech2_bestval_*.csv`.

### 1.5 Deliverables

| File | Content |
|---|---|
| `summary_accuracy_and_quality.json` | `RobustDNN` / `AWARE` blocks with the 12 required setting keys; required fields plus min/max, validity counts and the null-control fields; `_wm_only`, `_clean_unwatermarked`, `_embedding_latency`, `_meta`. Added by the rerun: `AWARE._adaptive_training_set`, `AWARE._adaptive_2000clip_subset_comparison`, `AWARE._fastspeech2_best_val_checkpoint`, `RobustDNN._null_control_recheck_on_aware12600_outputs` |
| `summary_rows_for_excel.csv` | rows in the column order of `AI-induced_distortion_accuracy` and `AI-induced_quality` (WM Only + 12 settings); extra rows for std, detection rate, clip count and null control |
| `per_clip_logs/<method>__<condition>.csv` | one row per clip: accuracy, bits correct, detection flag, ViSQOL, SECS, duration, RMS, validity flag |
| `per_clip_logs/raw/` | the raw decode / quality CSVs the merged logs are built from, incl. `*__null_*` controls and the 22.05 kHz-copy checks |
| `per_clip_logs/embed_timing_*.csv`, `embedding_latency_summary.json` | per-clip embedding latency |
| `training_curves.csv` | per-epoch validation losses of the six fine-tunes (`robustdnn_*`, `aware_*` = full split) and of the archived subset runs (`aware2k_*`) |
| `logs/` | stdout/stderr of every embedding, attack, training and synthesis run |

MUSHRA is a human listening test and was not measured; its row is left empty in the CSV.

`results/ai_induced_missing_complete_aware2k_backup/` is a complete copy of this directory as it
was before the rerun (2,000-clip AWARE adaptive numbers, per-clip logs, training logs). The
subset run's audio and models are kept next to the new ones as
`ai_distorted/tts/{Tacotron2,FastSpeech2}/aware2k` and `…/experiments/aware2k_*`.

## 2. Hardware and environments

| | |
|---|---|
| GPU | 1 × NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 96 GB, driver 595.91.07 |
| CPU / RAM / disk | Intel Core Ultra 9 285K (24 cores), 125 GB RAM, ~1.2 TB free |
| OS / tools | Linux, no sudo, no Docker; environments built with `uv` |

The Blackwell GPU (`sm_120`) needs PyTorch ≥ 2.7 / CUDA 12.8, so every PyTorch environment uses
`torch 2.7.0+cu128` rather than the versions pinned in the original model repositories.

| Env | Python | Key packages | Used for |
|---|---|---|---|
| `envs/dnn_wm` | 3.8.20 | tensorflow 2.12.0 (pip CUDA-11 libs, runs on Blackwell through PTX JIT; first call ≈ 68 s) | RobustDNN embed / decode |
| `envs/aware` | 3.11.18 | torch 2.7.0+cu128, resemblyzer 0.1.4, librosa 0.9.2, ViSQOL via `scripts/benchmark_utils` | AWARE embed / decode, ViSQOL, SECS, aggregation |
| `envs/tts_vc` | 3.11.18 | coqui-tts 0.28.0 (maintained fork), coqui-tts-trainer 0.4.0, torch 2.7.0+cu128 | YourTTS VC/TTS, Tacotron2, FastSpeech2, HiFi-GAN |
| `envs/vc` | 3.10.22 | torch 2.7.0+cu128, fairseq 0.12.2 | AdaIn-VC, FragmentVC, MediumVC |
| `envs/rvc` | 3.10.22 | torch 2.7.0+cu128, fairseq 0.12.2, faiss-cpu 1.8.0, av 12.3.0 | RVC |

## 3. What was run

### 3.1 Data and watermark embedding

* Dataset: official LJSpeech-1.1 at `$LJSPEECH_DIR` (13,100 wavs, original 2017
  file timestamps). Test set: the repo's 500-clip filelist; the other 12,600 clips form the
  attacker's training split (`watermarked_audio/filelists/`).
* RobustDNN: embed/decode copied verbatim from `scripts/13_large_dnn.py`. All 13,100 clips embedded.
* AWARE: embed/decode copied from `scripts/13_large_aware.py` (400-iteration per-clip optimisation).
  All 13,100 clips embedded (500 test + 12,600 training; the first run had embedded a seeded
  2,000-clip training subset, the rerun added the other 10,600); 0 embedding failures. AWARE
  output is up to 16 ms shorter than its input (frame alignment), nothing else differs in length.
* Output: `watermarked_audio/{robustdnn,aware}/wav16k` (decoder rate) and `wav22k` (TTS training rate).
  The 22.05 kHz copies decode identically (RobustDNN 0.9820, AWARE 1.0000 on the 500 test clips;
  AWARE 12,599 of the 12,600 training clips at 20/20 bits and one at 19/20,
  `per_clip_logs/raw/aware__train12600_22k__decode.csv`).

Sanity gate before any attack (500 test clips, decoded from the saved PCM-16 files):

| | Acc (required) | ViSQOL (≥ 4.0) | SECS (≥ 0.98) | Clean-audio false positives |
|---|---|---|---|---|
| RobustDNN | 0.9820 (≥ 0.96) — pass; 38 clips < 0.9, min 0.516 | 4.89 — pass | 0.997 — pass | **233 / 500 — fails**, see 4.1 |
| AWARE | 1.0000 (≥ 0.98) — pass | 4.84 — pass | 0.990 — pass | 0 / 500 — pass (clean mean 0.547, max 17/20) |

### 3.2 Attack models and checkpoints

No checkpoint URL was dead. Hashes are the first 16 hex digits of SHA-256.

| Attack | Checkpoint (path under repo unless absolute) | Source | SHA-256 |
|---|---|---|---|
| AdaIn-VC | `ai_distortions_code/vc/adaptive_voice_conversion/vctk_model.ckpt`, `attr.pkl` | speech.ee.ntu.edu.tw (author release) | `31d3a9361b756122` |
| FragmentVC | `vc/FragmentVC/checkpoints/{fragmentvc.pt, vocoder.pt, wav2vec_small.pt}` | GitHub release v1.0, fbaipublicfiles | `48db85f8d404b7f2`, `16798263328347b9`, `c66c39eaed1b79a6` |
| MediumVC | `vc/MediumVC/Any2Any/model/checkpoint-3900.pt` (+ d-vector, vendored HiFi-GAN `g_02500000`) | author Google Drive archive | `8f6e8b4031846d28` |
| YourTTS VC / TTS | `~/.local/share/tts/tts_models--multilingual--multi-dataset--your_tts` | Coqui model zoo | — |
| RVC | base: `third_party/RVC/assets/pretrained_v2/{f0G40k,f0D40k}.pth`, `hubert_base.pt`, `rmvpe.pt`; trained: `third_party/RVC/assets/weights/ljs_clean_test500.pth` | RVC WebUI tag `2.2.231006` (`9f2f055`), HF `lj1995/VoiceConversionWebUI` | trained model `7203990ff64e527b` |
| Tacotron2 init | `~/.local/share/tts/tts_models--en--ljspeech--tacotron2-DDC/model_file.pth` (step 278k) | Coqui model zoo | `9d121d9068896e5e` |
| FastSpeech2 init | `~/.local/share/tts/tts_models--en--ljspeech--fast_pitch/model_file.pth` (step 230k) | Coqui model zoo | `1779ef4ef9f9f3c0` |
| H-GAN / H-GAN* init | `~/.local/share/tts/vocoder_models--en--ljspeech--hifigan_v2/model_file.pth` (step 250k) | Coqui model zoo | `4047e93886faa1ab` |
| RobustDNN | `repos/dnn-audio-watermarking/{embedder_model,detector_model}` | repo | `b795715e733c99a0`, `0786a58781ff9691` |
| AWARE | no trained weights; detector initialised from the package's fixed seed (state hash `4e2cc1b1fba18482`) | repo | — |

VC attacks use the watermarked clip as `--source` and the clean recording of the same utterance
directory as `--target`. TTS attacks only ever see watermarked audio.

RVC was trained on the 500 clean test recordings (the same clean directory passed as `--target`):
40 kHz, v2, f0 = rmvpe, batch 4, 50 epochs (1,119 training segments; mel loss 35.0 → 19.3).

### 3.3 Adaptive fine-tunes (Tacotron2, FastSpeech2, HiFi-GAN)

Fine-tuned models live in `ai_distortions_code/tts/{Tacotron2,FastSpeech2}/experiments/<method>_*`.
Synthesis always uses the final checkpoint. One fine-tuned vocoder per watermark is shared by
both acoustic backbones. RobustDNN and AWARE use the identical protocol: the full 12,600-clip
watermarked training split, same batch size, learning rate and epochs. (The archived first AWARE
run used a 2,000-clip subset with the epoch count scaled to the same number of gradient steps;
it is listed below for reference.)

| Run | Data | Batch / LR | Epochs → steps | Validation loss (first → last) | Wall-clock* |
|---|---|---|---|---|---|
| RobustDNN Tacotron2 | 12,600 clips | 32 / 1e-5 const | 10 → 3,900 | decoder 0.265 → 0.234 (flat over last 3 epochs) | 7,313 s |
| RobustDNN FastSpeech2 | 12,600 | 32 / 1e-4 const | 40 → 15,600 | mel 0.502 → 0.563 (rises); total 2.634 → 2.581 | 2,935 s |
| RobustDNN HiFi-GAN | 12,600 | 16 / 1e-5 | 25 → 19,700 | mel-weighted G loss 15.58 → 14.39 (min 14.22) | 4,420 s |
| **AWARE Tacotron2** | 12,600 | 32 / 1e-5 const | 10 → 3,900 | decoder 0.252 → 0.2225 (0.2225 in the last two epochs) | 4,597 s |
| **AWARE FastSpeech2** | 12,600 | 32 / 1e-4 const | 40 → 15,600 | mel 0.453 → 0.494 (rises; lowest at the first evaluation, step 390); total 2.549 → 2.476 | 7,392 s |
| **AWARE HiFi-GAN** | 12,600 | 16 / 1e-5 | 25 → 19,700 | 16.13 → 15.07 (min 14.75 in the 17th of 25 epochs) | 2,771 s |
| AWARE Tacotron2, archived subset run | 2,000 | 32 / 1e-5 const | 63 → 3,906 | decoder 0.349 → 0.215 (flat from ≈ epoch 30) | 4,703 s |
| AWARE FastSpeech2, archived subset run | 2,000 | 32 / 1e-4 const | 252 → 15,624 | mel 0.522 → min 0.498 (epoch 11) → 0.666 | 4,127 s |
| AWARE HiFi-GAN, archived subset run | 2,000 | 16 / 1e-5 | 159 → 19,875 | 17.48 → 15.31 (min 15.09) | 2,939 s |

\* Wall-clock is with several jobs sharing the one GPU; it is not a clean per-run cost.

Stopping criterion. Tacotron2 and HiFi-GAN validation losses plateau. For FastSpeech2 the
validation mel loss is lowest after the first epoch for both watermarks on the full split and
then rises, while the total loss (which includes the aligner, duration, pitch and energy terms)
keeps falling. AWARE full split, validation mel loss every third epoch: 0.453, 0.460, 0.484,
0.478, 0.482, 0.482, 0.481, 0.487, 0.487, 0.503, 0.492, 0.487, 0.497, 0.494 (all 40 epochs are in
`training_curves.csv`). The rise therefore is not an artefact of the small subset. The final
checkpoint is the primary one: more exposure to watermarked audio is the condition most
favourable to the watermark surviving, so it is the conservative choice for a removal claim, and
its quality is closer to the spreadsheet than the best-val checkpoint's (section 1.4, where the
AWARE best-val checkpoint is evaluated as well; the trainer now keeps it via
`--target-loss loss_spec`). SECS under the released HiFi-GAN is ≥ 0.80 in all four cases
(RobustDNN 0.876, 0.888; AWARE 0.868, 0.879).

Details that differ from a plain "resume the LJSpeech checkpoint":

* **FastSpeech2 is initialised from FastPitch.** Coqui publishes no LJSpeech FastSpeech2
  checkpoint; 180 of 192 layers are restored and the energy predictor trains from scratch.
* **Tacotron2** restores `tacotron2-DDC` (character-based). The loss recipe is copied from the
  checkpoint's own config and the LR is constant 1e-5; the recipe defaults produced runaway
  (116 s) utterances after a few steps.
* **"H-GAN" = Coqui `hifigan_v2` (LJSpeech).** This is an assumption about what the paper calls the
  universal/pretrained HiFi-GAN. The release contains only the generator, so for H-GAN* the
  generator is restored and the discriminators start from random initialisation.
* The learning-rate scheduler is disabled: this trainer version steps NoamLR once per epoch,
  which collapses the LR after the first epoch.

### 3.4 Evaluation

* Accuracy: bit accuracy in [0, 1] per clip with each method's reference decoder; mean, population
  std, min, max, n.
* Detection: fraction of clips with k ≥ 292/512 (RobustDNN, nominal binomial FPR 8.38e-4) or
  k ≥ 18/20 (AWARE, nominal 2.01e-4).
* ViSQOL: `scripts/benchmark_utils.compute_visqol(mode="speech")`, degraded signal resampled to
  the reference rate; reference = clean LJSpeech utterance.
* SECS: Resemblyzer `VoiceEncoder` on CPU, as in `scripts/resemblyzer_secs_server.py`; same reference.
* Validity gate per clip: duration > 0.5 s, finite RMS, RMS ≥ 1e-3, SECS ≥ 0.5, duration ≤ 3× the
  reference. Flagged clips stay in the reported means; `acc_mean_valid_only` and the reasons are in the JSON.
* Null control (`scripts/ai_induced/run_null_controls.sh`): each detector is also run on the
  attack outputs produced from the *other* watermark, i.e. same attack, same speaker, no watermark
  of the tested method. For the adaptive settings the null audio comes from the other watermark's
  fine-tuned model. The AWARE baselines are decoded from the RobustDNN outputs and are untouched
  by the rerun. The RobustDNN baselines of the six adaptive settings were decoded from the AWARE
  outputs of the archived 2,000-clip run and are left as they were; decoding the new full-split
  AWARE outputs with the RobustDNN detector gives the same picture (supplementary,
  `raw/robustdnn__null12600_*`, JSON `RobustDNN._null_control_recheck_on_aware12600_outputs`):

  | Setting | RobustDNN Acc after attack | Baseline, as reported (acc / detected) | Baseline on full-split AWARE outputs |
  |---|---|---|---|
  | Tacotron2 G-Lim | 0.5453 | 0.5448 / 0.266 | 0.5428 / 0.254 |
  | Tacotron2 H-GAN | 0.6083 | 0.6176 / 0.598 | 0.6038 / 0.542 |
  | Tacotron2 H-GAN* | 0.5879 | 0.6058 / 0.548 | 0.6070 / 0.552 |
  | Fastspeech2 G-Lim | 0.5463 | 0.5416 / 0.270 | 0.5462 / 0.268 |
  | Fastspeech2 H-GAN | 0.6108 | 0.6023 / 0.548 | 0.6062 / 0.562 |
  | Fastspeech2 H-GAN* | 0.5987 | 0.6032 / 0.540 | 0.6050 / 0.538 |

Evaluator check. The demo manifest holds no per-clip SECS/ViSQOL values, so the requested
"reproduce the spreadsheet within ± 0.02 on a demo clip" could not be done literally. Instead the
per-attack means were compared with the eight methods already in `AI-induced_quality`, which
should be nearly method-independent:

| Setting | SECS here (RobustDNN / AWARE) | SECS in xlsx (range over 8 methods) | ViSQOL here | ViSQOL in xlsx |
|---|---|---|---|---|
| AdaIn-VC | 0.840 / 0.841 | 0.837–0.846 | 3.72 / 3.76 | 3.76–3.86 |
| FragmentVC | 0.755 / 0.751 | 0.747–0.762 | 2.97 / 2.97 | 2.99–3.05 |
| MediumVC | 0.682 / 0.683 | 0.665–0.685 | 2.57 / 2.59 | 2.50–2.58 |
| YourTTS VC | 0.908 / 0.908 | 0.904–0.910 | 3.90 / 3.93 | 3.91–4.00 |
| RVC | 0.947 / 0.946 | 0.934–0.940 | 4.00 / 4.00 | 4.01–4.06 |
| Tacotron2 G-Lim | 0.713 / 0.702 | 0.672–0.740 | 1.85 / 1.85 | 1.73–1.91 |
| Tacotron2 H-GAN | 0.876 / 0.868 | 0.838–0.882 | 2.73 / 2.75 | 2.49–2.84 |
| Tacotron2 H-GAN* | 0.884 / 0.875 | 0.844–0.930 | 2.80 / 2.81 | 2.53–2.86 |
| Fastspeech2 G-Lim | 0.703 / 0.654 | 0.704–0.716 | 1.99 / 1.84 | 1.77–1.85 |
| Fastspeech2 H-GAN | 0.888 / 0.879 | 0.880–0.896 | 2.97 / 2.90 | 2.62–2.76 |
| Fastspeech2 H-GAN* | 0.896 / 0.882 | 0.896–0.940 | 3.06 / 2.99 | 2.71–2.79 |
| YourTTS | 0.832 / 0.835 | 0.816–0.838 | 2.28 / 2.29 | 2.32–2.38 |

SECS is within 0.02 of the spreadsheet range everywhere except AWARE Fastspeech2 G-Lim (0.654 vs
≥ 0.704; the 2,000-clip model gave 0.666, so this is not a training-set-size effect). ViSQOL is
within 0.05 of the range for the VC attacks, YourTTS and Tacotron2. The FastSpeech2 ViSQOL values
are above the spreadsheet range (RobustDNN by 0.14–0.27; AWARE in range for G-Lim, 0.14 and 0.20
above for H-GAN and H-GAN*), consistent with a different FastSpeech2 starting point (FastPitch).

Independent spot-check: 25 random clips in each of four settings were re-decoded from the wavs in
a fresh process; all 100 bit counts match the logged rows. Repeated after the rerun on four of the
new AWARE settings (Tacotron2 H-GAN*, Fastspeech2 G-Lim, Fastspeech2 H-GAN, Fastspeech2 H-GAN
best-val): 100 of 100 match.

## 4. Findings and caveats

### 4.1 RobustDNN's released detector is not a 512-bit decoder — the 0-false-positive check fails

Decoding the 500 clean, unwatermarked test clips gives mean accuracy 0.586 (max 1.000) and 233
clips at k ≥ 292. This is a property of the released model, not contamination or a pipeline error:

* The dataset files are the pristine 2017 release.
* `message_pool.npy` holds 6 messages. On clean speech, individual 2-second chunks decode to pool
  messages almost exactly (e.g. chunk 2 of clean `LJ017-0183` equals message 0 in 512/512 bits;
  white noise decodes to message 1 at 0.994). Over 731 clean chunks the mean agreement with the
  six pool messages is 0.575 / 0.631 / 0.702 / 0.533 / 0.516 / 0.468, versus 0.5005 with 200
  random messages (only 0.05 % of those comparisons reach 292 bits).
* The embedder cannot carry a non-pool payload: a random 512-bit message decodes at 0.504 on 40
  clips, while pool messages 0 and 3 decode at 0.972 and 0.960.

Consequences for the paper: (a) the binomial FPR of 8.38e-4 does not apply to this model — its
empirical FPR at k ≥ 292 with payload 0 is ≈ 0.47; (b) "chance" for RobustDNN accuracy is ≈ 0.55–0.62
depending on the audio, not 0.5; (c) any other RobustDNN detection-rate numbers in the benchmark
computed with this threshold are affected the same way. `tpr_fpr_1e3` is reported as specified,
with the measured clean and per-attack baselines next to it. A statistic that is actually
calibrated (e.g. threshold set on clean audio) cannot be fixed at FPR ≤ 1e-3 here, because clean
clips reach 512/512.

### 4.2 Other caveats

* **AWARE adaptive attacks were first run on 2,000 training clips and then redone on the full
  12,600.** The reported numbers are the full-split ones; section 1.3 shows the two runs agree.
* **FastSpeech2 validation mel loss rises during fine-tuning** for both watermarks. The final
  checkpoint is reported; the best-validation checkpoint was evaluated for AWARE only (section
  1.4). For RobustDNN it was not saved (that run predates `--target-loss`), so no best-val
  RobustDNN numbers exist.
* **AWARE Fastspeech2 G-Lim has low SECS** (0.654, 0.050 below the spreadsheet range) and 6 clips
  with SECS just under the 0.5 validity line (0.44–0.50). They are kept in the mean and flagged;
  accuracy over valid clips only is 0.6597 (all clips: 0.6596).
* **WM-only ViSQOL.** The spreadsheet lists exactly 5 for every method; measured against the clean
  reference it is 4.89 (RobustDNN) and 4.84 (AWARE). The spreadsheet column appears to use a
  different convention; the measured values are reported.
* **A wrong-vocoder bug was caught and fixed before any H-GAN number was kept.** Coqui's
  `TTS(model_path=…, vocoder_name=…)` silently ignores the vocoder and falls back to Griffin-Lim.
  The first RobustDNN "Tacotron2 H-GAN" set came out with G-Lim quality (ViSQOL 1.84, SECS 0.713);
  it was deleted, the loader now resolves the vocoder to its checkpoint and aborts if none is
  loaded, and every synthesis log records the vocoder actually used.
* **Sentence splitting.** pySBD turns a closing quote after a full stop into its own "sentence"
  on 3 of the 500 test lines; a character-based Tacotron2 crashes on it. Fragments without a
  letter or digit are now dropped. The same cause made AWARE YourTTS stop at clip 391 once; it
  completed on resume.
* **MediumVC produces a few near-silent outputs** (1 clip below RMS 1e-3 for RobustDNN, 3 for
  AWARE; 12–13 clips with SECS < 0.5). They are kept in the means and flagged per clip;
  accuracy over valid clips only is 0.6252 / 0.5446 (all clips: 0.6245 / 0.5435).
* **Runaway Tacotron2 syntheses** (attention failure): AWARE Tacotron2 G-Lim `LJ002-0289`
  (117 s for a 6 s utterance) and `LJ044-0105` (16 s for 3 s); AWARE Tacotron2 H-GAN* `LJ044-0105`
  (9 s). Kept in the means and flagged; valid-only accuracy differs by ≤ 0.0001.
* **Library versions differ from the original repositories** (torch 2.7, coqui-tts 0.28 fork,
  fairseq 0.12, PyAV 12) because of the GPU; the compatibility patches are listed in section 6.
* **FragmentVC runs on CPU** (its TorchScript vocoder fails on GPU here) with `--seed 0`.
* Spreadsheet cell `AudioSeal / Tacotron2 G-Lim` reads 54.31, which looks like a percent entered
  in a [0, 1] column. Not touched.
* A positive control (a watermark known to survive adaptive TTS, e.g. Timbre = 1.0 in the
  spreadsheet) was not run through this fine-tuning setup; the match of the quality metrics in 3.4
  is the available evidence that the adaptive pipeline behaves like the original one.

## 5. Embedding latency: RobustDNN vs AWARE

Measured on the idle GPU, 16 kHz LJSpeech test clips (mean ≈ 6.3 s), first call of each process excluded.

| | s / clip (mean, median, p95) | s per audio-second | Projected: 2,000 clips | 12,600 clips | 13,100 clips |
|---|---|---|---|---|---|
| RobustDNN, 1 process | 0.078, 0.079, 0.113 | 0.012 | 0.04 h | 0.27 h | 0.28 h |
| AWARE, 1 process | 3.24, 3.23, 4.49 | 0.518 | 1.80 h | 11.35 h | 11.80 h |
| AWARE, 8 processes sharing the GPU through CUDA MPS | 4.53 per worker → 0.57 effective | — | 0.31 h | 1.98 h | 2.06 h |

AWARE embedding is ≈ 42× slower per clip than RobustDNN (one feed-forward pass vs a 400-step
optimisation). Without MPS, parallel AWARE processes gave no speed-up, and a single AWARE process
sharing the GPU with training jobs degraded to 10–45 s/clip (default GPU time-slicing penalises
many tiny kernels). The actual 2,000-clip subset run took ≈ 2.1 s/clip effective with 8 MPS
workers alongside three training jobs. RobustDNN's full-dataset run (0.115 s/clip mean, 13,100
clips) shared the GPU with other jobs.

Full-split rerun, measured: the remaining 10,600 AWARE training clips took 2.0 h of wall-clock
with no other GPU training job (projection above: 1.98 h for all 12,600, i.e. 1.67 h for 10,600).
10,142 of them ran with 8 MPS workers at 5.30 s per worker, i.e. 0.66 s/clip effective; the first
458 ran with 12 workers at 0.80 s/clip effective (partly next to a short trainer smoke test), so
more than 8 workers did not help. The 0.66 s is somewhat
above the 0.57 s idle benchmark; unrelated CPU jobs were running on the machine at the time.

## 6. Code changes

New, all under `scripts/ai_induced/`: `common.py`, `wm_robustdnn.py`, `wm_aware.py`
(embed / decode, resumable, per-clip logs), `eval_quality.py`, `run_zero_shot.sh`,
`run_adaptive_tts.sh`, `run_eval.sh`, `run_null_controls.sh`, `aggregate.py`,
`extract_training_curves.py`, `f0_cache_helper.py`, and for the rerun `run_aware_full_split.sh`
(one resumable command for fine-tunes → synthesis → evaluation → aggregation; adds the
`generate_fs2_bestval` stage and the 2,000-vs-12,600 comparison).

Edits to tracked files in `ai_distortions_code/` (uncommitted; `git diff` shows them):

| File | Change |
|---|---|
| `vc/adaptive_voice_conversion/generate.py`, `preprocess/tacotron/utils.py` | `--skip-existing`, `--shard`; unused TensorFlow import made optional |
| `vc/FragmentVC/{generate.py, convert_batch.py, models/utils.py}` | `--skip-existing`, `--shard`; device from env; fairseq 0.12 and torch 2.7 loading |
| `vc/MediumVC/Any2Any/meldataset.py`, new `wav2mel_compat.py` | Python re-implementation of the scripted `wav2mel.pt`, which no longer loads |
| `vc/YourTTS/generate.py`, `tts/YourTTS/generate.py` | in-process Coqui API instead of the removed CLI flags; `--skip-existing`, `--filelist`, `--limit` |
| `vc/RVC/train.py` | v2 @ 40 kHz uses `configs/v1/40k.json`, as the WebUI does |
| `vc/RVC/generate.py` | `--skip-existing`; RVC's own argparse no longer sees this script's options; `rmvpe_root` default |
| `tts/common/experiment.py` | coqui-tts 0.28 API shims; vocoder-name fix and vocoder assertion; punctuation-only sentence fragments dropped; `--skip-existing` |
| `tts/Tacotron2/train.py`, `tts/FastSpeech2/train.py` | `--pretrained-config` (text front-end, architecture and loss recipe taken from the checkpoint), `--lr-scheduler`, `--save-step`, final checkpoint save; FastSpeech2 only (rerun): `--target-loss`, so `best_model.pth` is the checkpoint with the lowest validation mel loss |
| `tts/common/vocoder.py` | legacy checkpoint conversion, explicit generator restore, `--pretrained-config`, `--lr-disc`, final save |

Outside the repo's tracked files: `third_party/RVC/infer/lib/audio.py` (`av.open` modes `"rb"`/`"wb"` → `"r"`/`"w"`
for current PyAV). `watermarked_audio/` and `ai_distorted/` are excluded through `.git/info/exclude`.

## 7. Reproducing

Every step is resumable (existing wavs and CSV rows are skipped).

```bash
# 1. embed (test 500 + training split), 16 kHz + 22.05 kHz copies
envs/dnn_wm/bin/python scripts/ai_induced/wm_robustdnn.py embed --filelist watermarked_audio/filelists/ljs_all_filelist.txt \
    --out-dir watermarked_audio/robustdnn/wav16k --out-22k-dir watermarked_audio/robustdnn/wav22k
envs/aware/bin/python scripts/ai_induced/wm_aware.py embed --filelist <test filelist, then watermarked_audio/filelists/ljs_train_filelist.txt> \
    --out-dir watermarked_audio/aware/wav16k --out-22k-dir watermarked_audio/aware/wav22k [--shard i/8]

# 2. sanity gate, then zero-shot attacks
scripts/ai_induced/run_eval.sh <method> wm_only clean_unwatermarked
scripts/ai_induced/run_zero_shot.sh <method>            # AdaIn-VC, FragmentVC, MediumVC, YourTTS VC, YourTTS

# 3. RVC: ai_distortions_code/vc/RVC/train.py (clean test500, 50 epochs), then generate.py per method

# 4. adaptive TTS
scripts/ai_induced/run_adaptive_tts.sh robustdnn watermarked_audio/filelists/ljs_train_filelist.txt tacotron2 fastspeech2 hifigan generate
scripts/ai_induced/run_aware_full_split.sh    # AWARE, full split: 3 fine-tunes in parallel, generate (+ FastSpeech2 best-val), eval, aggregate
# (archived subset run: T2_EPOCHS=63 FS2_EPOCHS=252 HG_EPOCHS=159 run_adaptive_tts.sh aware ljs_train_subset2000_seed20270601.txt ...)

# 5. evaluate and aggregate
scripts/ai_induced/run_eval.sh <method>; scripts/ai_induced/run_null_controls.sh
envs/aware/bin/python scripts/ai_induced/aggregate.py
```

Running several GPU jobs at once on this machine needs a CUDA MPS daemon (a private
`CUDA_MPS_PIPE_DIRECTORY` keeps other users unaffected) and a per-process memory cap
(`CUDA_MPS_PINNED_DEVICE_MEM_LIMIT`): the FastSpeech2 trainer otherwise grows to ≈ 80 GB of
cached GPU memory and starves the other jobs.

## 8. Not done

* FastSpeech2 best-validation-checkpoint evaluation for RobustDNN (checkpoint not kept; would need
  a re-run of that fine-tune, ≈ 1–2 h).
* MUSHRA listening scores.
* A positive control for the adaptive fine-tuning budget (e.g. Timbre).
* No changes were written to `accuracy.xlsx`; the rows to paste are in `summary_rows_for_excel.csv`.
