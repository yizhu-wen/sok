#!/usr/bin/env bash
# Decode + quality-score every available condition of one watermark method.
#
#   run_eval.sh <robustdnn|aware> [condition ...]      (default: every condition whose dir exists)
#
# Writes per-utterance CSVs to results/ai_induced_missing_complete/per_clip_logs/raw/:
#   <method>__<condition>__decode.csv    bit accuracy (+ validity stats)   [method's own env]
#   <method>__<condition>__quality.csv   ViSQOL + SECS vs clean reference  [envs/aware]
# Both steps are resumable (rows already in the CSV are skipped).
set -uo pipefail
METHOD="${1:?method}"; shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FL="$ROOT/ai_distortions_code/tts/YourTTS/ljs_audio_text_test_filelist.txt"
OUT="$ROOT/results/ai_induced_missing_complete/per_clip_logs/raw"
A="$ROOT/ai_distorted"
mkdir -p "$OUT"

case "$METHOD" in
    robustdnn) DEC=("$ROOT/envs/dnn_wm/bin/python" "$ROOT/scripts/ai_induced/wm_robustdnn.py") ;;
    aware)     DEC=("$ROOT/envs/aware/bin/python" "$ROOT/scripts/ai_induced/wm_aware.py") ;;
    *) echo "unknown method $METHOD"; exit 2 ;;
esac

# condition -> directory | naming (name = filelist filenames, index = 1.wav..500.wav) | quality?
declare -A DIR=(
    [wm_only]="$ROOT/watermarked_audio/$METHOD/wav16k|name|1"
    [clean_unwatermarked]="$ROOT/watermarked_audio/clean/test500|name|0"
    [adain_vc]="$A/vc/AdaIn-VC/$METHOD/rm_wm|index|1"
    [fragmentvc]="$A/vc/FragmentVC/$METHOD/rm_wm|index|1"
    [mediumvc]="$A/vc/MediumVC/$METHOD/rm_wm|index|1"
    [yourtts_vc]="$A/vc/YourTTS_VC/$METHOD/rm_wm|index|1"
    [rvc]="$A/vc/RVC/$METHOD/rm_wm|index|1"
    [tacotron2_glim]="$A/tts/Tacotron2/$METHOD/gl|index|1"
    [tacotron2_hgan]="$A/tts/Tacotron2/$METHOD/u_hifi|index|1"
    [tacotron2_hgan_star]="$A/tts/Tacotron2/$METHOD/fine_hifi|index|1"
    [fastspeech2_glim]="$A/tts/FastSpeech2/$METHOD/gl|index|1"
    [fastspeech2_hgan]="$A/tts/FastSpeech2/$METHOD/u_hifi|index|1"
    [fastspeech2_hgan_star]="$A/tts/FastSpeech2/$METHOD/fine_hifi|index|1"
    [yourtts]="$A/tts/YourTTS/$METHOD/rm_wm|index|1"
    # supplementary (only evaluated when named explicitly): FastSpeech-2 best-validation-mel checkpoint
    [fastspeech2_bestval_glim]="$A/tts/FastSpeech2/${METHOD}_fs2_bestval/gl|index|1"
    [fastspeech2_bestval_hgan]="$A/tts/FastSpeech2/${METHOD}_fs2_bestval/u_hifi|index|1"
    [fastspeech2_bestval_hgan_star]="$A/tts/FastSpeech2/${METHOD}_fs2_bestval/fine_hifi|index|1"
)
ORDER=(wm_only clean_unwatermarked adain_vc fragmentvc mediumvc yourtts_vc rvc tacotron2_glim tacotron2_hgan
       tacotron2_hgan_star fastspeech2_glim fastspeech2_hgan fastspeech2_hgan_star yourtts)
CONDS=("$@"); [[ ${#CONDS[@]} -eq 0 ]] && CONDS=("${ORDER[@]}")

for cond in "${CONDS[@]}"; do
    IFS='|' read -r dir naming quality <<< "${DIR[$cond]:?unknown condition $cond}"
    n=$(ls "$dir" 2>/dev/null | grep -c '\.wav$')
    if [[ "$n" -eq 0 ]]; then echo "[$METHOD] $cond: no wavs in $dir, skipping"; continue; fi
    idx=(); [[ "$naming" == index ]] && idx=(--index-named)
    "${DEC[@]}" decode --dir "$dir" --filelist "$FL" "${idx[@]}" \
        --out-csv "$OUT/${METHOD}__${cond}__decode.csv" 2>&1 | grep -E "decode done|Error|Traceback" 
    if [[ "$quality" == 1 ]]; then
        "$ROOT/envs/aware/bin/python" "$ROOT/scripts/ai_induced/eval_quality.py" --dir "$dir" --filelist "$FL" "${idx[@]}" \
            --out-csv "$OUT/${METHOD}__${cond}__quality.csv" --workers "${EVAL_WORKERS:-6}" 2>&1 | grep -E "quality done|Error|Traceback"
    fi
    echo "[$METHOD] $cond evaluated ($n wavs on disk)"
done
