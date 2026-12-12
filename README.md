# SoK: Is Audio Watermarking Robust to Removal Attacks?

Artifact for the ACM AsiaCCS 2027 submission *"SoK: Is Audio Watermarking
Robust to Removal Attacks?"*. It contains everything behind the paper's
three contributions: the systematic review of 195 audio watermarking methods,
the robustness benchmark of 10 open-source baselines under 131 removal-attack
settings, and the targeted composite-attack and ablation studies. A
Docker + Gradio demo lets you run the benchmark's watermarks and digital
attacks on your own audio.

![Interactive demo](assets/demo-screenshot.png)

## Repository map

| Module (Appendix A) | Folder | Paper |
| --- | --- | --- |
| **1. Systematic review**: search pipeline, PRISMA screening logs, ICORE 2026 / SJR 2025 venue audit, 195-paper two-stage full-text audit with page-numbered verbatim quotes | [`literature_review/`](literature_review/README.md) | Sections 2, 4; Appendix C |
| **2. Robustness benchmark**: 10 baselines, 5 datasets, 131 attack settings (5,865 evaluated pairs) | `accuracy.xlsx`, `scripts/`, `ai_distortions_code/`, `repos/`, [`results/`](results/README.md) | Sections 5–7.2; Appendix E |
| **3. Composite attacks, nominal-FPR (≤ 10⁻³) detection, controlled Timbre ablation** | [`composite_ablation/`](composite_ablation/README.md) | Section 7.3 (Tables 6–7) |
| Interactive demo (Docker + Gradio) | `demo/`, `Dockerfile`, `install.sh`, `install_local.sh` | — |

```text
.
├── accuracy.xlsx                 # 131-setting robustness tables + quality sheets
├── literature_review/            # Module 1
├── scripts/                      # Module 2: benchmark runners (13_*), timing (14_*), plots
│   ├── ai_induced/               #   RobustDNN / AWARE VC + TTS runs
│   └── timing_10models/          #   10-baseline latency benchmark (Table 11)
├── ai_distortions_code/          # Module 2: VC (5 models) and TTS (3 backbones) attack runners
├── repos/                        # vendored Timbre, AWARE, RobustDNN code + checkpoints
├── results/                      # raw outputs (AI-induced RobustDNN / AWARE, latency)
├── composite_ablation/           # Module 3
├── demo/                         # Gradio app + method workers
└── demo_audio_clips/, index.html # listening examples for every attack family
```

## Evaluated watermarking methods

| Method | Type | Payload (bits) | Benchmark runner |
| --- | --- | ---: | --- |
| Timbre | AI-based | 10 | `scripts/13_large_timbre.py` |
| AudioSeal | AI-based | 16 | `scripts/13_large_audioseal.py` |
| WavMark | AI-based | 16 (+16 sync) | `scripts/13_large_wavmark.py` |
| SilentCipher | AI-based | 40 (15 in Section 7.3) | `scripts/13_large_silentcipher.py` |
| RobustDNN | AI-based | 512 | `scripts/13_large_dnn.py` |
| AWARE | AI-based | 20 | `scripts/13_large_aware.py` |
| audiowmark | Traditional | 128 | `scripts/13_large_audiowmark.py` |
| FSVC | Traditional | 40 | `scripts/13_large_kosta.py` |
| Patchwork | Traditional | 40 | `scripts/13_large_kosta.py` |
| Norm-space | Traditional | 40 | `scripts/13_large_kosta.py` |

## Attack settings (131)

| Family | Settings | Baselines | Code |
| --- | ---: | ---: | --- |
| Digital-level: pitch shift, time stretch, Gaussian noise, bitcrush, MP3, background noise, cutting, high-/low-pass, sample suppression, resampling, reverberation | 114 | 10 | `scripts/benchmark_utils.py` |
| Physical-level: loudspeaker-to-microphone re-recording at 0.5 / 2.5 / 5 m and two device swaps | 5 | 9 (AWARE released after the recording session) | recorded audio; quality in `accuracy.xlsx` |
| AI-induced: AdaIN-VC, FragmentVC, MediumVC, YourTTS-VC, RVC; YourTTS, Tacotron 2 and FastSpeech 2 with Griffin-Lim / HiFi-GAN / fine-tuned HiFi-GAN | 12 | 10 | `ai_distortions_code/`, `scripts/ai_induced/` |

The benchmark runner's distortion table also contains two resampling targets
(16 kHz and 22.05 kHz) that leave 16 kHz audio unchanged; they are not counted
in the 114 digital settings reported in the paper.

## Datasets

All audio is normalized to 16 kHz. Clips are sampled with a fixed seed (42).

| Dataset | Domain | Clips used | Source |
| --- | --- | --- | --- |
| LJSpeech | speech | 2,000 (digital); 500 held-out test + 12,600 training (AI-induced) | <https://keithito.com/LJ-Speech-Dataset/> |
| LibriSpeech | speech | 2,000; 30 `test-clean` clips for Section 7.3 | <https://www.openslr.org/12> |
| DAPS | speech | `clean` studio subset (100 recordings, 20 speakers × 5 scripts) | <https://zenodo.org/records/4660670> |
| M4Singer | music (singing) | 2,000 | <https://github.com/M4Singer/M4Singer> |
| MoisesDB | music (multitrack) | 2,000 | <https://github.com/moises-ai/moises-db> |

`scripts/16_sample_dataset.py` draws the samples (for DAPS, point it at the
`clean/` folder, which holds exactly the 100 recordings). Background noise
uses DEMAND and reverberation uses the AIR impulse responses.

## Running the benchmark

One command runs all 10 methods over every automated digital-level setting on
every dataset present under `SOK_DATASET_DIR`:

```bash
./run_benchmarks.sh                              # everything
./run_benchmarks.sh --methods audioseal,kosta    # a subset
```

For each method and dataset the runner embeds the watermark, applies the
digital-level attacks, decodes, and measures bit recovery accuracy plus
SI-SNR, PESQ, ESTOI, ViSQOL and SECS against the clean original. Each method
has its own environment manifest in `requirements/` because their
dependencies conflict.

The AI-induced attacks need their own model pipelines: see
`ai_distortions_code/vc/README.md`, `ai_distortions_code/tts/README.md` and,
for RobustDNN and AWARE, [`scripts/ai_induced/`](scripts/ai_induced/README.md).
The 10-baseline latency numbers come from `scripts/timing_10models/`.
`scripts/plot_ai_radars.py` redraws the AI-induced radar charts from
`accuracy.xlsx`.

## Interactive demo (Docker + Gradio)

The demo runs in four steps: load a clip (or the bundled LibriSpeech
example), embed it with any of the 10 watermarks, apply digital-level attacks
with the benchmark's exact settings, and read the results. Results show, per
method, how many attacked clips the watermark survived (bit recovery ≥ 0.80,
the paper's threshold) and how many removals kept quality (ViSQOL ≥ 3); a
per-clip table with bit recovery, SI-SNR, ViSQOL and the decoded payload; and
a side-by-side player with spectrograms of the clean, watermarked and
attacked audio.

```bash
./install.sh
```

The script installs Docker if it is missing (Linux; on macOS it points you to
Docker Desktop), builds the image, and starts the demo at
<http://localhost:7860>. The image is CPU-only and bundles three isolated
Python environments, the `audiowmark` CLI built from source, and the model
checkpoints (pre-downloaded at build time). The first build takes
20–40 minutes.

**No Docker or no sudo.** On a shared server, build the same three
environments under `envs/` without root:

```bash
./install_local.sh            # add --cpu to force CPU-only torch wheels
```

It needs `python3.10` or `python3.11` with `venv`. CUDA wheels are used when a
GPU is detected; `ffmpeg` is fetched from PyPI if missing; `audiowmark` is
built only when its C++ dependencies are present (otherwise that one method
shows as unavailable). For a demo running on a remote server, forward the
port with `ssh -L 7860:localhost:7860 <user>@<server>`.

## Ethics

All experiments use public datasets and ran offline. The VC and TTS attack
code wraps publicly released models and is provided so that the benchmark can
be reproduced and extended by watermark designers.

## Licenses

Vendored third-party code keeps its own license file: `repos/*/LICENSE`,
`composite_ablation/traditional_wm/LICENSE`, and the upstream projects under
`ai_distortions_code/`. The source datasets are not redistributed (links
above); `demo_audio_clips/` holds short derived listening examples, and
`composite_ablation/data/` holds the 43 LibriSpeech clips (CC BY 4.0) used in
Section 7.3.
