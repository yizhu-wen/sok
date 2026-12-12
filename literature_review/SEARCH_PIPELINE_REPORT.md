# Final Curated Literature Search Pipeline Report (2017 – Nov 2026)

**Run Date:** 2026-11-30 (Includes full manual boundary audit & 100% Paradigm/Domain classification)  

**Target Venue:** ACM AsiaCCS 2027 (*SoK: Is Audio Watermarking Robust to Removal Attacks?*)  

**Time Window:** January 2017 – November 2026 (post-Hua et al. 2016 cutoff)

## 1. Final PRISMA-Style Screening Funnel (Audited)

| Pipeline Stage | Count | Notes |
|---|---:|---|
| 1. Raw records retrieved across all logged queries | **9,279** | OpenAlex (18 keyword + 13 top-venue sweeps), Crossref (7 title + 11 venue sweeps), arXiv API, Manual proceedings verification |
| 2. Unique works after DOI + normalized-title deduplication (2017–2026) | **2,969** | Merges arXiv preprints into their published peer-reviewed versions |
| 3. Audio-modality watermarking candidates (pre-screened) | **1,022** | Removed 1,947 off-topic records (image/LLM/text/3D watermarking from broad queries) |
| 4. Passed Significance Criteria (ICORE 2026 + SJR 2025 + >10 cites/yr) | **351** | Excluded 671 low-impact/unranked/Q3-Q4/low-citation preprints (incl. 2 false CORE acronym matches: CCC & ICST) |
| 5. Excluded after Topic & Manual Boundary Review | **135** | NON_AUDIO (68), BOUNDARY_FRAGILE_ZERO (29), MODEL_WATERMARK (10), OFF_TOPIC (9), NON_CONTENT_ACOUSTIC (7), BOUNDARY_QUANTUM (6), NON_RESEARCH (4), SELF_PREPRINT (1), STEGANOGRAPHY_OR_OTHER (1) |
| **6. Final Included Corpus (Total)** | **216** | **195 Robust Audio Watermarking Methods** + **8 Surveys/SoKs** + **13 Benchmarks & Attack Studies** |
| &nbsp;&nbsp;↳ Included Methods — Peer-Reviewed Only (incl. ICASSP) | **193** | Excludes 2 evaluated/high-impact unpublished preprints (WavMark, AWARE) |
| &nbsp;&nbsp;↳ Included Methods — Strict CORE A*/A + SJR Q1/Q2 + >10c/yr | **177** | Excludes ICASSP papers with ≤10 cites/yr (`Multiconference` in ICORE 2026) & unpublished preprints |

## 2. Complete P0 Evolution Statistics (100% Classified — 0 Unspecified across all 194 Methods)

### 2.1 Paradigm × Domain Matrix (Replaces Basic Table 3 in Section 4.1)

| Design Paradigm | Time-Domain | Transform-Domain (STFT/DWT/DCT/FFT/SVD) | Learned Latent / Codec / Token | Total | Share |
|---|---:|---:|---:|---:|---:|
| **Traditional** | 13 | 105 | 0 | **118** | 60.5% |
| **AI-Based** | 6 | 46 | 25 | **77** | 39.5% |
| **Total** | **19** | **151** | **25** | **195** | **100.0%** |

### 2.2 Year-by-Year Evolution: From Traditional to AI-Based Audio Watermarking (2017–2026)

| Year | Total Methods | Traditional | AI-Based | AI Share (%) | Transform | Time | Latent/Codec/Token | AI-Gen/Deepfake Focus | Code Mentioned |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2017 | 13 | 13 | 0 | 0.0% | 11 | 2 | 0 | 0 | 0 |
| 2018 | 18 | 18 | 0 | 0.0% | 18 | 0 | 0 | 0 | 0 |
| 2019 | 17 | 17 | 0 | 0.0% | 14 | 3 | 0 | 0 | 0 |
| 2020 | 9 | 8 | 1 | 11.1% | 8 | 1 | 0 | 0 | 0 |
| 2021 | 11 | 10 | 1 | 9.1% | 9 | 2 | 0 | 0 | 0 |
| 2022 | 18 | 15 | 3 | 16.7% | 16 | 1 | 1 | 1 | 0 |
| 2023 | 16 | 10 | 6 | 37.5% | 14 | 1 | 1 | 1 | 1 |
| 2024 | 22 | 7 | 15 | 68.2% | 15 | 6 | 1 | 9 | 1 |
| 2025 | 35 | 10 | 25 | 71.4% | 22 | 1 | 12 | 16 | 3 |
| 2026 | 36 | 10 | 26 | 72.2% | 24 | 2 | 10 | 13 | 3 |
| **Total** | **195** | **118** | **77** | **39.5%** | **151** | **19** | **25** | **40** | **8** |

### 2.3 Application Focus & Target Modality Shift (2017–2021 vs. 2022–2026)

- **Copyright/Provenance**: 2017–2021 = 10/68 (14.7%) → 2022–2026 = 35/127 (27.6%)
- **Desync/Cropping**: 2017–2021 = 15/68 (22.1%) → 2022–2026 = 19/127 (15.0%)
- **Physical/Over-the-Air**: 2017–2021 = 2/68 (2.9%) → 2022–2026 = 6/127 (4.7%)
- **AI-Gen/Deepfake/Cloning**: 2017–2021 = 0/68 (0.0%) → 2022–2026 = 40/127 (31.5%)

**Target Modality (All 194 Methods):**
- `General Audio`: **119** (61.0%)
- `Speech`: **67** (34.4%)
- `Speech/Music`: **6** (3.1%)
- `Music`: **3** (1.5%)

### 2.4 Top Publishing Venues (Curated 194 Methods)

| Venue | Rank | # Methods |
|---|---|---:|
| Multimedia Tools and Applications | SJR2025:Q1 | 23 |
| ICASSP | ICORE2026:Multiconference | 16 |
| Interspeech | ICORE2026:A | 14 |
| IEEE Access | SJR2025:Q1 | 11 |
| IEEE/ACM Transactions on Audio Speech and Language Processing | SJR2025:Q1 | 9 |
| International Journal of Speech Technology | SJR2025:Q2 | 8 |
| IEEE Transactions on Information Forensics and Security | SJR2025:Q1 | 7 |
| IEEE Signal Processing Letters | SJR2025:Q1 | 7 |
| Signal Processing | SJR2025:Q1 | 6 |
| Digital Signal Processing: A Review Journal | SJR2025:Q2 | 6 |
| Applied Sciences (Switzerland) | SJR2025:Q2 | 5 |
| ACM MM | ICORE2026:A* | 5 |
| IEEE Transactions on Multimedia | SJR2025:Q1 | 4 |
| ICML | ICORE2026:A* | 3 |
| Entropy | SJR2025:Q2 | 3 |
| Arabian Journal for Science and Engineering | SJR2025:Q1 | 3 |
| AAAI | ICORE2026:A* | 3 |
| Wireless Personal Communications | SJR2025:Q2 | 3 |
| Applied Acoustics | SJR2025:Q1 | 2 |
| NeurIPS | ICORE2026:A* | 2 |

## 3. Manual Boundary Audit Log (36 Borderline/False-Positive Papers Removed)

Full table saved to `processed/manual_boundary_audit_log.csv`. Breakdown of manual removals:
- `EXCLUDED_MODEL_WATERMARK`: **9**
- `EXCLUDED_OFF_TOPIC`: **8**
- `EXCLUDED_BOUNDARY_FRAGILE_ZERO`: **8**
- `EXCLUDED_NON_CONTENT_ACOUSTIC`: **4**
- `EXCLUDED_SIGNIFICANCE`: **2**
- `EXCLUDED_NON_RESEARCH`: **2**
- `INCLUDED_METHOD`: **1**
- `EXCLUDED_NON_AUDIO`: **1**
- `EXCLUDED_STEGANOGRAPHY_OR_OTHER`: **1**

## 4. Included Surveys & SoKs (8 Papers — For Updating Table 2)

| Year | Venue | Rank | Cites | Title | Authors |
|---:|---|---|---:|---|---|
| 2025 | IEEE S&P | A* | 142 | SoK: Watermarking for AI-Generated Content | Xuandong Zhao, Sam Gunn, Miranda Christ et al. |
| 2025 | Accepted by ICLR 2025 workshop on GenAI Watermarking | Workshop | 25 | Watermarking for AI Content Detection: A Review on Text, Visual, and Audio Modalities | Lele Cao |
| 2025 | Applied Sciences (Switzerland) | Q2 | 2 | Audio Watermarking: Review, Analysis, and Classification of the Most Recent Conventional Cutting-Edge Results | Carlos Jair Santin-Cruz, Gordana Jovanović Doleček |
| 2024 | Multimedia Tools and Applications | Q1 | 24 | Survey of imperceptible and robust digital audio watermarking systems | Salah Euschi, Narima Zermi, Amine Khaldi et al. |
| 2023 | IEEE Transactions on Computational Social Systems | Q1 | 205 | Data Hiding With Deep Learning: A Survey Unifying Digital Watermarking and Steganography | Zihan Wang, Olivia Byrnes, Hu Wang et al. |
| 2022 | Computer Communications | Q1 | 87 | Survey on watermarking methods in the artificial intelligence domain and beyond | Preetam Amrit, Amit Kumar Singh |
| 2020 | Multimedia Tools and Applications | Q1 | 106 | A Recent Survey on Multimedia and Database Watermarking | Sanjay Kumar, Binod Kumar Singh, Mohit Yadav |
| 2019 | IEEE Access | Q1 | 58 | A Survey on Reversible Watermarking for Multimedia Content: A Robustness Overview | Alejandra Feregrino-Uribe Menendez-Ortiz, Claudia Feregrino-Uribe, Rogelio Hasimoto-Beltrán et al. |

## 5. Included Benchmarks & Attack/Evaluation Studies (13 Papers — For Updating Table 2)

| Year | Venue | Rank | Cites | Title | Authors |
|---:|---|---|---:|---|---|
| 2026 | AAAI | A* | 9 | Yours or Mine? Overwriting Attacks Against Neural Audio Watermarking | Association for Artificial Intelligence 2026, Hanqing Guo, Chenpei Huang et al. |
| 2026 | IEEE Access | Q1 | 5 | DeepMark Benchmark: Redefining Audio Watermarking Robustness | Slavko Kovačević, Elena Nešović, Kosta Pavlović et al. |
| 2026 | ICASSP | Multiconference | 3 | The Impact of Audio Watermarking on Audio Anti-Spoofing Countermeasures | Zhenshan Zhang, Xueping Zhang, Yechen Wang et al. |
| 2026 | Interspeech | A | 1 | Learning to Evade: Adaptive Attacks on Audio Watermarking | Weikang Ding, Hanqing Guo, Rui Duan et al. |
| 2026 | IEEE Signal Processing Letters | Q1 | 1 | The Watermark Shortcut: How Provenance Marking Sabotages Audio Deepfake Detection | Nicolas M. Müller, Pascal Debus |
| 2026 | Interspeech | A | 0 | VoxWatermark: A Large-Scale Benchmark for Audio Watermark Detection under Perturbations | Farnaz Sedaghati, Yuxi Wang, Zicheng Weng et al. |
| 2026 | IEEE Transactions on Multimedia | Q1 | 0 | Exploiting Neural Speech Enhancement Models to Undermine Voice Watermarking | Angel Manuel Gomez, Juan M. Martín-Doñas, Antonio M. Peinado |
| 2025 | Interspeech | A | 32 | A Comprehensive Real-World Assessment of Audio Watermarking Algorithms: Will They Survive Neural Codecs? | Yigitcan Özer, Woosung Choi, Joan Serrà et al. |
| 2025 | ICLR 2025 Workshop on GenAI Watermarking | Workshop | 31 | Deep Audio Watermarks are Shallow: Limitations of Post-Hoc Watermarking Techniques for Speech | Patrick O’Reilly, Zeyu Jin, Jiaqi Su et al. |
| 2025 | Interspeech | A | 8 | A Comparative Study on Proactive and Passive Detection of Deepfake Speech | Chia-Hua Wu, Wanying Ge, Xin Wang et al. |
| 2024 | NeurIPS | A* | 76 | AudioMarkBench: Benchmarking Robustness of Audio Watermarking | Hongbin Liu, Moyang Guo, Zhengyuan Jiang et al. |
| 2021 | Scientific Reports | Q1 | 8 | Evaluation of digital watermarking on subjective speech quality | Yann Kowalczuk, Jan Holub |
| 2019 | Multimedia Tools and Applications | Q1 | 6 | Ambiguity attacks on SVD audio watermarking approach using chaotic encrypted images | Noureddine Mehallegue, Khaled Loukhaoukha, Khalil Zebbiche et al. |

## 6. Brand-New 2026 Peer-Reviewed Methods (36 Papers)

| Date | Venue | Rank | Paradigm | Domain | Title | DOI |
|---|---|---|---|---|---|---|
| 2026 | Systems and Soft Computing | Q2 | Traditional | Transform | Blind audio watermarking for medical data authentication using fractional Charlier transform and adaptive dithered quantization index modulation | 10.1016/j.sasc.2026.200464 |
| 2026 | Interspeech | A | AI-Based | Latent/Token | Latent-Mark: An Audio Watermark Robust to Neural Codec Compression | 10.21437/interspeech.2026-1979 |
| 2026 | ICML | A* | AI-Based | Latent/Token | Hidden in Plain Tokens: Simply Robust, Gradient-Free Watermark for Synthetic Audio | 10.48550/arxiv.2605.25967 |
| 2026 | Expert Systems with Applications | Q1 | Traditional | Time | Fragment-energy audio watermarking resilient to de-synchronization attacks | 10.1016/j.eswa.2025.128980 |
| 2026 | IEEE Transactions on Consumer Electronics | Q1 | AI-Based | Transform | Q-AudioShield: Quantum-Resilient Audio Watermarking and Authentication Framework for Secure CIoT Multimedia Streams | 10.1109/tce.2025.3646370 |
| 2026 | Artificial Intelligence | Q1 | AI-Based | Latent/Token | P2Mark: Plug-and-play parameter-level watermarking for neural speech generation | 10.1016/j.artint.2026.104627 |
| 2026 | ICASSP | Multiconference | AI-Based | Transform | AURA: A Stegaformer-Based Scalable Deep Audio Watermark with Extreme Robustness | 10.1109/icassp55912.2026.11462806 |
| 2026 | Multimedia Tools and Applications | Q1 | Traditional | Transform | Audio watermarking for medical traceability based on local entropy and perceptual modeling | 10.1007/s11042-026-21441-0 |
| 2026 | Cyber Security and Applications | Q1 | AI-Based | Transform | A robust audio watermarking method based on dual-encoder U-Net and short-time Fourier transform | 10.1016/j.csa.2026.100129 |
| 2026 | IEEE Transactions on Consumer Electronics | Q1 | Traditional | Transform | HATSAS: Hybrid Attack Tolerant Watermarking Framework for Speech and Audio Signals | 10.1109/tce.2026.3656957 |
| 2026 | Signal, Image and Video Processing | Q2 | AI-Based | Transform | A Multi-band Robust Watermarking for Speech Legitimacy Authentication | 10.1007/s11760-026-05367-6 |
| 2026 | IEEE Transactions on Dependable and Secure Computing | Q1 | AI-Based | Transform | When Unlearnable Examples Cooperate With Watermarking: A Dual Voice Data Protection Against Unauthorized Exploitation | 10.1109/tdsc.2025.3648349 |
| 2026 | NeurIPS | A* | Traditional | Transform | Asymmetric Phase Coding Audio Watermarking | 10.48550/arxiv.2605.07241 |
| 2026 | Integration | Q2 | Traditional | Transform | Real-time FPGA implementation of a blind audio watermarking scheme based on discrete cosine transform and improved spread spectrum | 10.1016/j.vlsi.2026.102743 |
| 2026 | AAAI | A* | AI-Based | Latent/Token | Anchor Watermark: Robust Attribution for Diffusion-based Text-to-Audio Model | 10.1609/aaai.v40i39.40561 |
| 2026 | IEEE Signal Processing Letters | Q1 | AI-Based | Latent/Token | LAW: A Training-Free Latent Watermark for Diffusion-Generated Audio Attribution | 10.1109/lsp.2026.3702794 |
| 2026 | Signal Processing | Q1 | Traditional | Transform | A hybrid Chebyshev-SVD based approach for robust audio watermarking application | 10.1016/j.sigpro.2025.110279 |
| 2026 | ICASSP | Multiconference | AI-Based | Transform | A Feature-Optimized Audio Watermarking Algorithm with Adaptive Embedding Strength | 10.1109/icassp55912.2026.11462469 |
| 2026 | Speech Communication | Q1 | AI-Based | Transform | Hybrid-domain audio watermarking using Simplifying Graph Convolution | 10.1016/j.specom.2026.103456 |
| 2026 | Digital Signal Processing: A Review Journal | Q2 | AI-Based | Transform | Robust audio watermarking with learnable embedding technique and genetic optimization | 10.1016/j.dsp.2026.106372 |
| 2026 | IEEE Transactions on Multimedia | Q1 | AI-Based | Transform | CANARY: Collision-Free Audio Watermarking for Proactive Deepfake Detection | 10.1109/tmm.2026.3724740 |
| 2026 | Multimedia Tools and Applications | Q1 | AI-Based | Transform | A robust audio watermarking system with SC-SGELU-DCNN and BCC algorithm for security | 10.1007/s11042-026-21865-8 |
| 2026 | Arabian Journal for Science and Engineering | Q1 | Traditional | Transform | A Robust Audio Watermarking using hybrid FFT-FLT-AT Technique with High Imperceptibility | 10.1007/s13369-026-11548-9 |
| 2026 | IEEE Transactions on Multimedia | Q1 | Traditional | Transform | Audio Watermarking Method With Optimized Embedding Strength Based on DCT-SWT-SVD | 10.1109/tmm.2026.3664991 |
| 2026 | Scientific Reports | Q1 | Traditional | Transform | Pleasant audio watermarking based on musical arrangement techniques focused on preventing musical unpleasant | 10.1038/s41598-026-70586-3 |
| 2026 | Interspeech | A | AI-Based | Latent/Token | AudioNoisePrints: Model-free audio watermarking using spatial correlation in flow matching TTS | 10.21437/interspeech.2026-2165 |
| 2026 | ACM MM | A* | AI-Based | Latent/Token | SSTMark: Robust Training-Free Semantic-Level Speech Watermarking | 10.1145/3767308.3835732 |
| 2026 | IEEE Signal Processing Letters | Q1 | AI-Based | Time | Reinforced Temporally Sparse Gating for High-Fidelity Speech Watermarking | 10.1109/lsp.2026.3690581 |
| 2026 | Computer Speech and Language | Q2 | AI-Based | Transform | FusionMark: Dual-domain speech watermarking via differential convolution and auditory adversarial training | 10.1016/j.csl.2026.102067 |
| 2026 | IEEE Transactions on Information Forensics and Security | Q1 | AI-Based | Transform | VocaLock: Watermark-Based Detection of Zero-Shot Voice Conversion Manipulation and Timbre Attribution | 10.1109/tifs.2026.3723197 |
| 2026 | ICASSP | Multiconference | AI-Based | Transform | Linguard: Authenticating Speech Recordings Using Speech Recognition and Watermark | 10.1109/icassp55912.2026.11462384 |
| 2026 | Interspeech | A | AI-Based | Latent/Token | Countering Neural Audio Codec Distortions in Watermarking with Adaptive Restoration | 10.21437/interspeech.2026-953 |
| 2026 | IEEE Transactions on Biometrics, Behavior, and Identity Science | Q1 | AI-Based | Latent/Token | AudioAuth: A Dual-Watermarking Framework for Robust Audio Integrity and Source Attribution | 10.1109/tbiom.2026.3679274 |
| 2026 | Interspeech | A | AI-Based | Transform | Phoneme-Aware Mamba Watermark: An Active Defense System Against Purified Speech Deepfakes | 10.21437/interspeech.2026-2105 |
| 2026 | Interspeech | A | AI-Based | Latent/Token | DuraMark: Duration-Embedded Watermarking in LLM-based TTS | 10.21437/interspeech.2026-2298 |
| 2026 | IEEE Signal Processing Letters | Q1 | AI-Based | Transform | Protecting Your Voice: Temporal-Aware Robust Watermarking | 10.1109/lsp.2026.3724105 |

## 7. Reproducible Artifact Index

- `logs/search_log.csv` — Full query log (source, query, date, returned & fetched counts)
- `reference/icore2026.csv` — Official ICORE 2026 conference ranks (987 venues)
- `reference/sjr_2025_quartiles.csv` — Official SCImago SJR 2025 Best Quartiles (30,161 journals)
- `processed/included_methods.csv` — Final **195** curated & 100%-classified robust audio watermarking methods
- `processed/included_surveys.csv` — Final **8** prior surveys/SoKs (authors' own 2025 arXiv preprint excluded)
- `processed/included_benchmarks_attacks.csv` — Final **13** benchmarks & attack/evaluation studies
- `processed/excluded_after_significance.csv` — All **135** post-significance exclusions with explicit codes
- `processed/manual_boundary_audit_log.csv` — All **36** manual boundary audit decisions