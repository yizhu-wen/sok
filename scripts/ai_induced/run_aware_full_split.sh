#!/usr/bin/env bash
# AWARE adaptive TTS on the FULL 12,600-clip watermarked training split (same protocol and epoch
# budgets as RobustDNN: Tacotron2 10 ep, FastSpeech2 40 ep, HiFi-GAN 25 ep).
#
#   run_aware_full_split.sh            (resumable; every stage skips finished work)
#
# Prerequisite: watermarked_audio/aware/wav22k holds all clips of ljs_train_filelist.txt
#   (wm_aware.py embed --filelist watermarked_audio/filelists/ljs_train_filelist.txt ... [--shard i/8]).
# The three fine-tunes run in parallel; run it with a CUDA MPS daemon + per-process memory cap
# in the environment (see run_report.md, section 7).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
S="$ROOT/scripts/ai_induced"
FL="$ROOT/watermarked_audio/filelists/ljs_train_filelist.txt"
TEST_FL="$ROOT/ai_distortions_code/tts/YourTTS/ljs_audio_text_test_filelist.txt"
RAW="$ROOT/results/ai_induced_missing_complete/per_clip_logs/raw"
LOG="$ROOT/results/ai_induced_missing_complete/logs"
A="$ROOT/ai_distorted/tts"

missing=0
while IFS='|' read -r name _; do
    [[ -f "$ROOT/watermarked_audio/aware/wav22k/${name%.wav}.wav" ]] || missing=$((missing + 1))
done < "$FL"
if [[ "$missing" -gt 0 ]]; then echo "ABORT: $missing training clips are not embedded yet"; exit 1; fi
echo "[full-split] all $(wc -l < "$FL") training clips present"

# training data check: every 22.05 kHz training copy must still decode (runs next to the fine-tunes)
"$ROOT/envs/aware/bin/python" "$S/wm_aware.py" decode --dir "$ROOT/watermarked_audio/aware/wav22k" --filelist "$FL" \
    --out-csv "$RAW/aware__train12600_22k__decode.csv" > "$LOG/decode_aware_train12600_22k.log" 2>&1 &

for stage in tacotron2 fastspeech2 hifigan; do
    "$S/run_adaptive_tts.sh" aware "$FL" "$stage" &
done
wait
for run in Tacotron2/experiments/aware_tacotron2 FastSpeech2/experiments/aware_fastspeech2 Tacotron2/experiments/aware_hifigan_star; do
    [[ -f "$ROOT/ai_distortions_code/tts/$run/DONE" ]] || { echo "ABORT: $run did not finish"; exit 1; }
done

"$S/run_adaptive_tts.sh" aware "$FL" generate generate_fs2_bestval

conds=(tacotron2_glim tacotron2_hgan tacotron2_hgan_star fastspeech2_glim fastspeech2_hgan fastspeech2_hgan_star)
[[ -d "$A/FastSpeech2/aware_fs2_bestval" ]] && conds+=(fastspeech2_bestval_glim fastspeech2_bestval_hgan fastspeech2_bestval_hgan_star)
"$S/run_eval.sh" aware "${conds[@]}"

# Supplementary: RobustDNN detector on the new AWARE attack outputs (no RobustDNN watermark in them).
# Written to *__null12600_*; the RobustDNN null-control CSVs of the first run are left untouched.
declare -A SUB=(
    [tacotron2_glim]="Tacotron2|gl" [tacotron2_hgan]="Tacotron2|u_hifi" [tacotron2_hgan_star]="Tacotron2|fine_hifi"
    [fastspeech2_glim]="FastSpeech2|gl" [fastspeech2_hgan]="FastSpeech2|u_hifi" [fastspeech2_hgan_star]="FastSpeech2|fine_hifi"
)
for cond in "${!SUB[@]}"; do
    IFS='|' read -r base leaf <<< "${SUB[$cond]}"
    "$ROOT/envs/dnn_wm/bin/python" "$S/wm_robustdnn.py" decode --dir "$A/$base/aware/$leaf" --filelist "$TEST_FL" --index-named \
        --out-csv "$RAW/robustdnn__null12600_${cond}__decode.csv" 2>&1 | grep -E "decode done|Error|Traceback"
done

"$ROOT/envs/aware/bin/python" "$S/extract_training_curves.py"
"$ROOT/envs/aware/bin/python" "$S/aggregate.py"
echo "[full-split] pipeline finished"
