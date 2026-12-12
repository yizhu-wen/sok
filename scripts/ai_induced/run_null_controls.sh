#!/usr/bin/env bash
# Cross-method null control: decode the attack outputs produced from the OTHER watermark with
# this method's detector. Those files never carried this method's watermark, so the result is the
# decoder's no-watermark baseline *after the same attack* (same speaker, same vocoder artefacts).
# Needed because bit accuracy on unwatermarked audio is not 0.5 for every detector
# (RobustDNN's released detector is strongly biased towards its message pool).
#
#   run_null_controls.sh            -> per_clip_logs/raw/<method>__null_<condition>__decode.csv
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
FL="$ROOT/ai_distortions_code/tts/YourTTS/ljs_audio_text_test_filelist.txt"
OUT="$ROOT/results/ai_induced_missing_complete/per_clip_logs/raw"
A="$ROOT/ai_distorted"
declare -A SUB=(
    [adain_vc]="vc/AdaIn-VC|rm_wm" [fragmentvc]="vc/FragmentVC|rm_wm" [mediumvc]="vc/MediumVC|rm_wm"
    [yourtts_vc]="vc/YourTTS_VC|rm_wm" [rvc]="vc/RVC|rm_wm"
    [tacotron2_glim]="tts/Tacotron2|gl" [tacotron2_hgan]="tts/Tacotron2|u_hifi" [tacotron2_hgan_star]="tts/Tacotron2|fine_hifi"
    [fastspeech2_glim]="tts/FastSpeech2|gl" [fastspeech2_hgan]="tts/FastSpeech2|u_hifi" [fastspeech2_hgan_star]="tts/FastSpeech2|fine_hifi"
    [yourtts]="tts/YourTTS|rm_wm"
)
for pair in "robustdnn aware" "aware robustdnn"; do
    read -r METHOD OTHER <<< "$pair"
    case "$METHOD" in
        robustdnn) DEC=("$ROOT/envs/dnn_wm/bin/python" "$ROOT/scripts/ai_induced/wm_robustdnn.py") ;;
        aware)     DEC=("$ROOT/envs/aware/bin/python" "$ROOT/scripts/ai_induced/wm_aware.py") ;;
    esac
    for cond in "${!SUB[@]}"; do
        IFS='|' read -r base leaf <<< "${SUB[$cond]}"
        dir="$A/$base/$OTHER/$leaf"
        [[ "$(ls "$dir" 2>/dev/null | grep -c '\.wav$')" -gt 0 ]] || continue
        "${DEC[@]}" decode --dir "$dir" --filelist "$FL" --index-named \
            --out-csv "$OUT/${METHOD}__null_${cond}__decode.csv" 2>&1 | grep -E "Error|Traceback"
        echo "[$METHOD] null control on $OTHER/$cond done"
    done
done
