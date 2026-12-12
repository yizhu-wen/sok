#!/usr/bin/env bash
# Zero-shot AI-induced attacks for one watermark method:
#   AdaIn-VC, FragmentVC, MediumVC, YourTTS VC   (watermarked source + clean target reference)
#   YourTTS TTS                                  (watermarked speaker prompt only)
# Outputs: ai_distorted/{vc,tts}/<Attack>/<method>/rm_wm/{1..500}.wav  (filelist order)
# Resumable: every runner skips wavs that already exist.
#
#   scripts/ai_induced/run_zero_shot.sh robustdnn [attack ...]
set -uo pipefail

METHOD="${1:?usage: run_zero_shot.sh <robustdnn|aware> [adain fragment medium yourtts_vc yourtts_tts]}"
shift
ATTACKS=("$@")
[[ ${#ATTACKS[@]} -eq 0 ]] && ATTACKS=(medium yourtts_vc yourtts_tts adain fragment)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC="$ROOT/watermarked_audio/$METHOD/wav16k"
CLEAN="$ROOT/watermarked_audio/clean/test500"
VC="$ROOT/ai_distortions_code/vc"
TTS="$ROOT/ai_distortions_code/tts"
LOG="$ROOT/results/ai_induced_missing_complete/logs"
OUT="$METHOD/rm_wm"
N=500
mkdir -p "$LOG"
export COQUI_TOS_AGREED=1

count() { ls "$1" 2>/dev/null | grep -c '\.wav$'; }

for attack in "${ATTACKS[@]}"; do
    t0=$(date +%s)
    case "$attack" in
    adain)   # small GPU model + CPU Griffin-Lim vocoder: 8 index-sharded workers
        cd "$VC/adaptive_voice_conversion"
        for i in 0 1 2 3 4 5 6 7; do
            OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
                "$ROOT/envs/vc/bin/python" generate.py --source "$SRC" --target "$CLEAN" --output "$OUT" \
                --skip-existing --shard "$i/8" > "$LOG/vc_adain_${METHOD}_$i.log" 2>&1 &
        done
        wait
        dir="$ROOT/ai_distorted/vc/AdaIn-VC/$OUT" ;;
    fragment)  # CPU (original device); 5 batch-sharded workers, 2 threads each
        cd "$VC/FragmentVC"
        for i in 0 1 2 3 4; do
            OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
                "$ROOT/envs/vc/bin/python" generate.py --source "$SRC" --target "$CLEAN" --output "$OUT" \
                --seed 0 --skip-existing --shard "$i/5" > "$LOG/vc_fragment_${METHOD}_$i.log" 2>&1 &
        done
        wait
        dir="$ROOT/ai_distorted/vc/FragmentVC/$OUT" ;;
    medium)
        dir="$ROOT/ai_distorted/vc/MediumVC/$OUT"
        if [[ "$(count "$dir")" -lt $N ]]; then
            cd "$VC/MediumVC"
            LD_LIBRARY_PATH="$ROOT/third_party/libsox${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
                "$ROOT/envs/vc/bin/python" generate.py --source "$SRC" --target "$CLEAN" --output "$OUT" \
                --scratch-out-dir "Any2Any/output_$METHOD" > "$LOG/vc_medium_${METHOD}.log" 2>&1
        fi ;;
    yourtts_vc)
        cd "$VC/YourTTS"
        "$ROOT/envs/tts_vc/bin/python" generate.py --source "$SRC" --target "$CLEAN" --output "$OUT" \
            --skip-existing > "$LOG/vc_yourtts_${METHOD}.log" 2>&1
        dir="$ROOT/ai_distorted/vc/YourTTS_VC/$OUT" ;;
    yourtts_tts)
        cd "$TTS/YourTTS"
        "$ROOT/envs/tts_vc/bin/python" generate.py --target "$SRC" --output "$OUT" \
            --skip-existing > "$LOG/tts_yourtts_${METHOD}.log" 2>&1
        dir="$ROOT/ai_distorted/tts/YourTTS/$OUT" ;;
    *) echo "unknown attack $attack"; exit 2 ;;
    esac
    echo "[$METHOD] $attack: $(count "$dir")/$N wavs in $(( $(date +%s) - t0 )) s -> $dir"
done
