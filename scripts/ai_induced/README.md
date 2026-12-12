# AI-induced attacks on RobustDNN and AWARE

These scripts produced the RobustDNN and AWARE columns of the AI-induced
results (Section 7.2.4, `AI-induced_distortion_accuracy` and
`AI-induced_quality` in `accuracy.xlsx`). The other eight baselines were run
earlier with the generic runners in `ai_distortions_code/`; these scripts
apply the same VC/TTS models to the two baselines that need their own
environments.

Protocol: 500-clip LJSpeech evaluation split
(`ai_distortions_code/tts/YourTTS/ljs_audio_text_test_filelist.txt`);
fine-tuned TTS trained on the remaining 12,600 watermarked clips; decoding
at 16 kHz; detection at a nominal target FPR ≤ 10⁻³ (RobustDNN k ≥ 292/512, AWARE
k ≥ 18/20, see `common.py`).

| Step | Script | Environment |
| --- | --- | --- |
| Embed (test split and 12,600-clip training split) | `wm_robustdnn.py embed`, `wm_aware.py embed` | `envs/dnn_wm`, `envs/aware` |
| Frozen VC (AdaIN-VC, FragmentVC, MediumVC, YourTTS-VC) and YourTTS | `run_zero_shot.sh <method>` | `envs/vc`, `envs/tts_vc` |
| Fine-tuned TTS (Tacotron 2 / FastSpeech 2 × Griffin-Lim / HiFi-GAN / fine-tuned HiFi-GAN) | `run_adaptive_tts.sh`, `run_aware_full_split.sh` | `envs/tts_vc` |
| Decode + ViSQOL / SECS per clip | `run_eval.sh <method>` | method env + `envs/aware` |
| Cross-method null control (decode the other method's attack outputs) | `run_null_controls.sh` | method env |
| Training curves, final tables | `extract_training_curves.py`, `aggregate.py` | any env with numpy |

RVC (`ai_distortions_code/vc/RVC/{train,generate}.py`, `envs/rvc`) is
trained once on the 500 clean target recordings and then converts each
method's watermarked clips; checkpoint versions are listed in `run_report.md`.

Outputs go to `results/ai_induced_missing_complete/`:
`summary_accuracy_and_quality.json`, `summary_rows_for_excel.csv`,
per-utterance CSVs in `per_clip_logs/`, embedding latency in
`embedding_latency_summary.json`, and a full account of checkpoints, epochs
and caveats in `run_report.md`. The earlier AWARE run with a 2,000-clip
fine-tuning subset is kept in `results/ai_induced_missing_complete_aware2k_backup/`
for the comparison in `run_report.md` §1.3; the paper uses the 12,600-clip run.

Paths: the scripts expect LJSpeech at `data/LJSpeech-1.1` (override with
`SOK_LJS_DIR`), write watermarked audio to `watermarked_audio/` and attack
outputs to `ai_distorted/`, and look for virtualenvs under `envs/` built from
`requirements/{dnn_wm,aware}.txt` and the per-model `requirements.txt` files
in `ai_distortions_code/`. Paths inside the released logs and CSVs are
relative to the repository root.
