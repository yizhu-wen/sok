#!/usr/bin/env bash
# Adaptive / adaptive* TTS attacks for one watermark method (attacker only has watermarked audio).
#
#   run_adaptive_tts.sh <method> <train_filelist> <stage> [stage ...]
#
# stages
#   tacotron2    fine-tune Coqui LJSpeech Tacotron2-DDC on <method>-watermarked audio
#   fastspeech2  fine-tune FastSpeech-2 (ForwardTTS) initialised from Coqui LJSpeech FastPitch
#   hifigan      fine-tune Coqui LJSpeech HiFi-GAN v2 on the same watermarked audio (adaptive*)
#   generate     synthesise the 500 test sentences for the 6 settings:
#                  {Tacotron2,FastSpeech2}/<method>/{gl,u_hifi,fine_hifi}/{1..500}.wav
#   generate_fs2_bestval
#                same 3 FastSpeech-2 settings, but from the checkpoint with the lowest validation
#                mel loss (best_model.pth, kept via --target-loss loss_spec) instead of the final
#                one -> FastSpeech2/<method>_fs2_bestval/{gl,u_hifi,fine_hifi}. Skipped when the
#                best checkpoint is the final one.
# Budgets (epochs) via env: T2_EPOCHS, FS2_EPOCHS, HG_EPOCHS. A finished stage leaves a DONE
# marker and is skipped on restart; generation skips existing wavs.
set -uo pipefail

METHOD="${1:?method}"; FILELIST="$(realpath "${2:?train filelist}")"; shift 2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PY="$ROOT/envs/tts_vc/bin/python"
TTS="$ROOT/ai_distortions_code/tts"
WAV22="$ROOT/watermarked_audio/$METHOD/wav22k"
LOG="$ROOT/results/ai_induced_missing_complete/logs"
MODELS="$HOME/.local/share/tts"
T2_PRE="$MODELS/tts_models--en--ljspeech--tacotron2-DDC"
FP_PRE="$MODELS/tts_models--en--ljspeech--fast_pitch"
HG_PRE="$MODELS/vocoder_models--en--ljspeech--hifigan_v2"
HG_NAME="vocoder_models/en/ljspeech/hifigan_v2"
mkdir -p "$LOG"
export COQUI_TOS_AGREED=1
# One BLAS/OpenMP thread per process: the Coqui data-loader workers compute mel spectrograms on
# CPU and otherwise spawn ~24 threads each, oversubscribing the machine and starving the GPU.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1

latest_ckpt() { ls -t "$1"/*/checkpoint_*.pth 2>/dev/null | head -1; }

for stage in "$@"; do
    t0=$(date +%s)
    case "$stage" in
    tacotron2)
        cd "$TTS/Tacotron2"; run="experiments/${METHOD}_tacotron2"
        if [[ ! -f "$run/DONE" ]]; then
            rm -rf "$run"
            "$PY" train.py --target "$WAV22" --train-filelist "$FILELIST" --output "${METHOD}_tacotron2" \
                --restore-path "$T2_PRE/model_file.pth" --pretrained-config "$T2_PRE/config.json" \
                --batch-size 32 --eval-batch-size 16 --lr 1e-5 --lr-scheduler none \
                --epochs "${T2_EPOCHS:-10}" --num-loader-workers 6 --precompute-workers 8 \
                > "$LOG/train_tacotron2_${METHOD}.log" 2>&1 && touch "$run/DONE"
        fi ;;
    fastspeech2)
        cd "$TTS/FastSpeech2"; run="experiments/${METHOD}_fastspeech2"
        if [[ ! -f "$run/DONE" ]]; then
            rm -rf "$run/coqui"   # keep complete phoneme/f0/energy caches of an interrupted run
            # Coqui skips the f0/energy precompute whenever the cache dir exists, so a cache that was
            # interrupted before its stats file was written must be rebuilt from scratch.
            [[ -f "$run/f0_cache/pitch_stats.npy" ]] || rm -rf "$run/f0_cache"
            [[ -f "$run/energy_cache/energy_stats.npy" ]] || rm -rf "$run/energy_cache"
            "$PY" train.py --target "$WAV22" --train-filelist "$FILELIST" --output "${METHOD}_fastspeech2" \
                --restore-path "$FP_PRE/model_file.pth" --pretrained-config "$FP_PRE/config.json" \
                --batch-size 32 --eval-batch-size 16 --lr 1e-4 --lr-scheduler none \
                --epochs "${FS2_EPOCHS:-40}" --num-loader-workers 6 --precompute-workers "${FS2_PRECOMPUTE_WORKERS:-12}" \
                --target-loss loss_spec \
                > "$LOG/train_fastspeech2_${METHOD}.log" 2>&1 && touch "$run/DONE"
        fi ;;
    hifigan)   # one adaptive* vocoder per watermark method, shared by both acoustic backbones
        cd "$TTS/Tacotron2"; run="experiments/${METHOD}_hifigan_star"
        if [[ ! -f "$run/DONE" ]]; then
            rm -rf "$run"
            "$PY" train_vocoder.py --target "$WAV22" --train-filelist "$FILELIST" --output "${METHOD}_hifigan_star" \
                --restore-path "$HG_PRE/model_file.pth" --pretrained-config "$HG_PRE/config.json" \
                --batch-size 16 --lr 1e-5 --epochs "${HG_EPOCHS:-25}" --num-loader-workers 6 \
                > "$LOG/train_hifigan_${METHOD}.log" 2>&1 && touch "$run/DONE"
        fi ;;
    generate)
        # Only finished fine-tunes are used (DONE marker): an intermediate checkpoint must never be
        # synthesised from, because --skip-existing would then keep those wavs forever.
        voc_ckpt=""
        [[ -f "$TTS/Tacotron2/experiments/${METHOD}_hifigan_star/DONE" ]] && \
            voc_ckpt="$(latest_ckpt "$TTS/Tacotron2/experiments/${METHOD}_hifigan_star/hifigan")"
        for backbone in Tacotron2 FastSpeech2; do
            cd "$TTS/$backbone"
            lower="$(echo "$backbone" | tr '[:upper:]' '[:lower:]')"
            ckpt=""
            [[ -f "experiments/${METHOD}_${lower}/DONE" ]] && ckpt="$(latest_ckpt "experiments/${METHOD}_${lower}/coqui")"
            if [[ -z "$ckpt" ]]; then echo "[$METHOD] $backbone fine-tune not finished yet"; continue; fi
            cfg="$(dirname "$ckpt")/config.json"
            echo "[$METHOD] $backbone acoustic checkpoint: $ckpt"
            "$PY" generate.py --model-path "$ckpt" --config-path "$cfg" --output "$METHOD/gl" --skip-existing \
                > "$LOG/gen_${lower}_gl_${METHOD}.log" 2>&1
            "$PY" generate.py --model-path "$ckpt" --config-path "$cfg" --vocoder-name "$HG_NAME" \
                --output "$METHOD/u_hifi" --skip-existing > "$LOG/gen_${lower}_u_hifi_${METHOD}.log" 2>&1
            if [[ -n "$voc_ckpt" ]]; then
                "$PY" generate.py --model-path "$ckpt" --config-path "$cfg" --vocoder-path "$voc_ckpt" \
                    --vocoder-config-path "$(dirname "$voc_ckpt")/config.json" \
                    --output "$METHOD/fine_hifi" --skip-existing > "$LOG/gen_${lower}_fine_hifi_${METHOD}.log" 2>&1
            else
                echo "[$METHOD] no fine-tuned vocoder checkpoint yet; skipping fine_hifi"
            fi
            for v in gl u_hifi fine_hifi; do
                echo "[$METHOD] $backbone/$v: $(ls "$ROOT/ai_distorted/tts/$backbone/$METHOD/$v" 2>/dev/null | grep -c '\.wav$') wavs"
            done
        done ;;
    generate_fs2_bestval)
        cd "$TTS/FastSpeech2"; run="experiments/${METHOD}_fastspeech2"
        [[ -f "$run/DONE" && -f "$TTS/Tacotron2/experiments/${METHOD}_hifigan_star/DONE" ]] || { echo "[$METHOD] fine-tunes not finished"; continue; }
        final="$(latest_ckpt "$run/coqui")"; best="$(dirname "$final")/best_model.pth"; cfg="$(dirname "$final")/config.json"
        best_step="$(ls "$(dirname "$final")"/best_model_*.pth | sed -E 's/.*best_model_([0-9]+)\.pth/\1/' | sort -n | tail -1)"
        final_step="$(basename "$final" | sed -E 's/checkpoint_([0-9]+)\.pth/\1/')"
        echo "[$METHOD] FastSpeech2 best-val-mel checkpoint: step $best_step ; final checkpoint: step $final_step"
        if [[ "$best_step" == "$final_step" ]]; then echo "[$METHOD] best == final, nothing to do"; continue; fi
        voc_ckpt="$(latest_ckpt "$TTS/Tacotron2/experiments/${METHOD}_hifigan_star/hifigan")"
        out="${METHOD}_fs2_bestval"
        "$PY" generate.py --model-path "$best" --config-path "$cfg" --output "$out/gl" --skip-existing \
            > "$LOG/gen_fastspeech2_bestval_gl_${METHOD}.log" 2>&1
        "$PY" generate.py --model-path "$best" --config-path "$cfg" --vocoder-name "$HG_NAME" \
            --output "$out/u_hifi" --skip-existing > "$LOG/gen_fastspeech2_bestval_u_hifi_${METHOD}.log" 2>&1
        "$PY" generate.py --model-path "$best" --config-path "$cfg" --vocoder-path "$voc_ckpt" \
            --vocoder-config-path "$(dirname "$voc_ckpt")/config.json" \
            --output "$out/fine_hifi" --skip-existing > "$LOG/gen_fastspeech2_bestval_fine_hifi_${METHOD}.log" 2>&1
        for v in gl u_hifi fine_hifi; do
            echo "[$METHOD] FastSpeech2 best-val/$v: $(ls "$ROOT/ai_distorted/tts/FastSpeech2/$out/$v" 2>/dev/null | grep -c '\.wav$') wavs"
        done ;;
    *) echo "unknown stage $stage"; exit 2 ;;
    esac
    status="finished"
    case "$stage" in tacotron2|fastspeech2|hifigan) [[ -f "$run/DONE" ]] || status="FAILED (see $LOG/train_${stage}_${METHOD}.log)" ;; esac
    echo "[$METHOD] stage $stage $status in $(( $(date +%s) - t0 )) s"
done
