"""Aggregate the per-utterance decode / quality CSVs into the deliverables.

Reads   results/ai_induced_missing_complete/per_clip_logs/raw/<method>__<condition>__{decode,quality}.csv
Writes  results/ai_induced_missing_complete/
            summary_accuracy_and_quality.json
            summary_rows_for_excel.csv
            per_clip_logs/<method>__<condition>.csv      (decode + quality + validity flags, one row per clip)
            embedding_latency_summary.json

Every number is computed from the per-clip rows (which in turn come from wavs on disk).
A setting without per-clip rows is emitted with nulls and status "not_run" - never filled in.

Run with any env that has numpy:  envs/aware/bin/python scripts/ai_induced/aggregate.py
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

RAW = C.RESULT_DIR / "per_clip_logs" / "raw"
OUT_CLIPS = C.RESULT_DIR / "per_clip_logs"
N_EXPECTED = 500

METHODS = {"robustdnn": "RobustDNN", "aware": "AWARE"}
# (condition id, key required by the task, accuracy-sheet header)
SETTINGS = [
    ("adain_vc", "AdaIn-VC"),
    ("fragmentvc", "FragmentVC"),
    ("mediumvc", "MediumVC"),
    ("yourtts_vc", "YourTTS VC"),
    ("rvc", "RVC"),
    ("tacotron2_glim", "Tacotron2 G-Lim"),
    ("tacotron2_hgan", "Tacotron2 H-GAN"),
    ("tacotron2_hgan_star", "Tacotron2 H-GAN*"),
    ("fastspeech2_glim", "Fastspeech2 G-Lim"),
    ("fastspeech2_hgan", "Fastspeech2 H-GAN"),
    ("fastspeech2_hgan_star", "Fastspeech2 H-GAN*"),
    ("yourtts", "YourTTS"),
]

# The 6 adaptive TTS settings (fine-tuned acoustic model; "*" additionally fine-tunes the vocoder).
ADAPTIVE = [c for c, _k in SETTINGS if c.startswith(("tacotron2_", "fastspeech2_"))]
# Supplementary AWARE conditions: FastSpeech-2 checkpoint with the lowest validation mel loss.
BESTVAL = {"fastspeech2_glim": "fastspeech2_bestval_glim", "fastspeech2_hgan": "fastspeech2_bestval_hgan",
           "fastspeech2_hgan_star": "fastspeech2_bestval_hgan_star"}
# First AWARE adaptive run (fine-tuned on a 2,000-clip subset), archived before the full-split rerun.
BACKUP_2K = C.RESULT_DIR.parent / "ai_induced_missing_complete_aware2k_backup"

# Validity gate for synthesized audio (so silent / broken synthesis is never read as "removal").
MIN_DURATION_S = 0.5
MIN_RMS = 1e-3          # -60 dBFS: anything below is treated as silence
MIN_SECS_REASONABLE = 0.5   # same-speaker attacks are expected well above this
MAX_DURATION_RATIO = 3.0    # runaway synthesis (e.g. attention failure): > 3x the reference duration


def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return x


def _read(path):
    return C.read_csv(path) if path.exists() else []


def _round(x, nd=4):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), nd)


def ref_durations():
    import soundfile as sf

    cache = C.RESULT_DIR / "per_clip_logs" / "reference_durations.csv"
    if cache.exists():
        return {r["key"]: float(r["duration_s"]) for r in C.read_csv(cache)}
    rows = [(name, sf.info(str(C.LJS_DIR / name)).duration) for name, _t in C.read_filelist()]
    C.append_rows(cache, ["key", "duration_s"], [[k, f"{d:.4f}"] for k, d in rows])
    return dict(rows)


def merge_condition(method, cond, ref_dur):
    """Join decode + quality rows by utterance and attach validity flags."""
    dec = {r["key"]: r for r in _read(RAW / f"{method}__{cond}__decode.csv")}
    qual = {r["key"]: r for r in _read(RAW / f"{method}__{cond}__quality.csv")}
    if not dec:
        return []
    k_thr, n_bits = C.K_THRESHOLD[method], C.N_BITS[method]
    rows = []
    for key in [name for name, _t in C.read_filelist()]:
        d = dec.get(key)
        if d is None:
            continue
        q = qual.get(key, {})
        dur, rms = _f(d.get("duration_s")), _f(d.get("rms"))
        acc, secs, visqol = _f(d.get("acc")), _f(q.get("secs")), _f(q.get("visqol"))
        bits_ok = int(d["bits_correct"]) if d.get("bits_correct") not in ("", None) else -1
        nb = int(d["n_bits"]) if d.get("n_bits") not in ("", None) else 0
        reasons = []
        if not (dur > MIN_DURATION_S):
            reasons.append("too_short")
        if not math.isfinite(rms):
            reasons.append("nan_rms")
        elif rms < MIN_RMS:
            reasons.append("silent")
        if not math.isfinite(acc):
            reasons.append("no_decode")
        if q and not math.isfinite(secs):
            reasons.append("secs_failed")
        elif q and secs < MIN_SECS_REASONABLE:
            reasons.append("low_secs")
        ratio = dur / ref_dur[key] if key in ref_dur and ref_dur[key] > 0 else float("nan")
        if math.isfinite(ratio) and ratio > MAX_DURATION_RATIO:
            reasons.append("runaway_duration")
        rows.append({
            "method": METHODS[method], "condition": cond, "key": key, "path": d.get("path", ""),
            "acc": d.get("acc", ""), "bits_correct": bits_ok if bits_ok >= 0 else "", "n_bits": nb or "",
            "detected_at_fpr_1e3": int(nb == n_bits and bits_ok >= k_thr),
            "visqol": q.get("visqol", ""), "secs": q.get("secs", ""),
            "sr": d.get("sr", ""), "duration_s": d.get("duration_s", ""), "ref_duration_s": f"{ref_dur.get(key, float('nan')):.4f}",
            "rms": d.get("rms", ""), "peak": d.get("peak", ""),
            "valid": int(not reasons), "invalid_reason": ";".join(reasons), "quality_error": q.get("error", ""),
            "_acc": acc, "_secs": secs, "_visqol": visqol, "_dur": dur,
        })
    return rows


def stats(rows, method, with_quality=True):
    if not rows:
        return None
    acc = np.array([r["_acc"] for r in rows], dtype=float)
    ok = np.isfinite(acc)
    det = np.array([r["detected_at_fpr_1e3"] for r in rows], dtype=float)
    valid = np.array([r["valid"] for r in rows], dtype=bool)
    out = {
        "acc_mean": _round(acc[ok].mean()) if ok.any() else None,
        "acc_std": _round(acc[ok].std(ddof=0)) if ok.any() else None,
        "acc_min": _round(acc[ok].min()) if ok.any() else None,
        "acc_max": _round(acc[ok].max()) if ok.any() else None,
        "tpr_fpr_1e3": _round(det.mean()),
        "num_clips": int(len(rows)),
        "num_expected": N_EXPECTED,
        "num_missing": int(N_EXPECTED - len(rows)),
        "num_invalid_clips": int((~valid).sum()),
        "acc_mean_valid_only": _round(acc[ok & valid].mean()) if (ok & valid).any() else None,
        "duration_mean_s": _round(float(np.nanmean([r["_dur"] for r in rows])), 3),
    }
    if with_quality:
        v = np.array([r["_visqol"] for r in rows], dtype=float)
        s = np.array([r["_secs"] for r in rows], dtype=float)
        out.update({
            "visqol_mean": _round(np.nanmean(v)) if np.isfinite(v).any() else None,
            "visqol_std": _round(np.nanstd(v)) if np.isfinite(v).any() else None,
            "visqol_num_scored": int(np.isfinite(v).sum()),
            "secs_mean": _round(np.nanmean(s)) if np.isfinite(s).any() else None,
            "secs_std": _round(np.nanstd(s)) if np.isfinite(s).any() else None,
            "secs_min": _round(np.nanmin(s)) if np.isfinite(s).any() else None,
            "secs_num_scored": int(np.isfinite(s).sum()),
        })
    reasons = {}
    for r in rows:
        for why in filter(None, r["invalid_reason"].split(";")):
            reasons[why] = reasons.get(why, 0) + 1
    out["invalid_reasons"] = reasons
    return out


def null_control(method, cond, tag="null"):
    """No-watermark baseline after the same attack (see run_null_controls.sh)."""
    rows = _read(RAW / f"{method}__{tag}_{cond}__decode.csv")
    acc = np.array([_f(r.get("acc")) for r in rows], dtype=float)
    acc_ok = acc[np.isfinite(acc)]
    if not len(acc_ok):
        return {"null_same_attack_acc_mean": None, "null_same_attack_detect_rate": None, "null_same_attack_num_clips": 0}
    k_thr, n_bits = C.K_THRESHOLD[method], C.N_BITS[method]
    det = [int(r.get("n_bits") not in ("", None) and int(r["n_bits"]) == n_bits and int(r["bits_correct"]) >= k_thr)
           for r in rows if r.get("bits_correct") not in ("", None)]
    return {"null_same_attack_acc_mean": _round(acc_ok.mean()), "null_same_attack_acc_std": _round(acc_ok.std()),
            "null_same_attack_detect_rate": _round(float(np.mean(det))) if det else None,
            "null_same_attack_num_clips": int(len(acc_ok))}


def write_clips(method, cond, rows):
    path = OUT_CLIPS / f"{method}__{cond}.csv"
    cols = [c for c in rows[0] if not c.startswith("_")]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow([r[c] for c in cols])


def latency_summary():
    """Per-clip embedding latency from the timing CSVs (first call of every process dropped: warm-up/JIT)."""
    groups = {
        "robustdnn_gpu_idle_single_process": ["embed_timing_robustdnn_idle_gpu.csv"],
        "robustdnn_gpu_full_dataset_run": ["embed_timing_robustdnn.csv"],
        "aware_gpu_idle_single_process": ["embed_timing_aware_idle_gpu.csv"],
        "aware_gpu_idle_8_mps_workers": sorted(p.name for p in OUT_CLIPS.glob("embed_timing_aware_idle_gpu_mps8_shard*.csv")),
        "aware_gpu_shared_single_process_test500": ["embed_timing_aware_test500.csv"],
        "aware_gpu_shared_8_mps_workers_train2000": sorted(p.name for p in OUT_CLIPS.glob("embed_timing_aware_train2000_mps8_shard*.csv")),
        # full-split rerun: 10,600 remaining training clips, GPU otherwise idle; the first 458 clips ran with
        # 12 workers (a short trainer smoke test shared the GPU for part of that time), the other 10,142 with 8
        "aware_gpu_12_mps_workers_train12600_first_part": sorted(p.name for p in OUT_CLIPS.glob("embed_timing_aware_train12600_mps12_shard*.csv")),
        "aware_gpu_8_mps_workers_train12600_main_part": sorted(p.name for p in OUT_CLIPS.glob("embed_timing_aware_train12600_mps8_shard*.csv")),
    }
    out = {}
    for tag, names in groups.items():
        t, a, first, workers = [], [], [], 0
        for fname in names:
            rows = _read(OUT_CLIPS / fname)
            if not rows:
                continue
            workers += 1
            first.append(float(rows[0]["embed_seconds"]))
            t += [float(r["embed_seconds"]) for r in rows[1:]]
            a += [float(r["audio_seconds"]) for r in rows[1:]]
        if not t:
            continue
        t, a = np.array(t), np.array(a)
        out[tag] = {
            "source": [f"per_clip_logs/{n}" for n in names],
            "parallel_workers": workers,
            "num_clips_timed": int(len(t)),
            "seconds_per_clip_mean": _round(t.mean(), 4),
            "seconds_per_clip_median": _round(float(np.median(t)), 4),
            "seconds_per_clip_p95": _round(float(np.quantile(t, 0.95)), 4),
            "first_call_seconds_mean": _round(float(np.mean(first)), 3),
            "audio_seconds_mean": _round(a.mean(), 3),
            "seconds_per_audio_second": _round(t.sum() / a.sum(), 4),
            "effective_seconds_per_clip_all_workers": _round(t.mean() / workers, 4),
        }
    n_train, n_all = 12600, 13100
    proj = {}
    for tag in ("robustdnn_gpu_idle_single_process", "aware_gpu_idle_single_process", "aware_gpu_idle_8_mps_workers"):
        if tag in out:
            eff = out[tag]["effective_seconds_per_clip_all_workers"]
            proj[tag] = {"hours_for_2000_clips": _round(eff * 2000 / 3600, 2),
                         "hours_for_12600_train_clips": _round(eff * n_train / 3600, 2),
                         "hours_for_13100_all_clips": _round(eff * n_all / 3600, 2)}
    out["projected_wall_clock"] = proj
    return out


def _paired_diff(rows_a, rows_b):
    """Per-utterance accuracy difference a - b over the clips present in both (mean, 95% CI, n)."""
    b = {r["key"]: _f(r["acc"]) for r in rows_b}
    d = np.array([_f(r["acc"]) - b[r["key"]] for r in rows_a if r["key"] in b], dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return None
    half = 1.96 * d.std(ddof=1) / math.sqrt(len(d))
    return {"mean": _round(d.mean()), "ci95_low": _round(d.mean() - half), "ci95_high": _round(d.mean() + half), "n": int(len(d))}


def aware_full_split_extras(block, ref_dur):
    """Extra AWARE blocks of the full-split rerun: training-set note, FastSpeech-2 best-val check, 2k comparison."""
    extra = {"_adaptive_training_set": {
        "clips": 12600, "filelist": "watermarked_audio/filelists/ljs_train_filelist.txt",
        "note": "AWARE adaptive TTS settings (Tacotron2 / Fastspeech2 x G-Lim / H-GAN / H-GAN*) are fine-tuned on the full "
                "12,600-clip watermarked training split with the same epochs as RobustDNN; the earlier 2,000-clip-subset "
                "run is archived in results/ai_induced_missing_complete_aware2k_backup/"}}
    key_of = dict(SETTINGS)
    # FastSpeech-2: checkpoint with the lowest validation mel loss vs the final checkpoint (primary)
    best = {}
    for cond, bcond in BESTVAL.items():
        rows = merge_condition("aware", bcond, ref_dur)
        st = stats(rows, "aware")
        if st is None:
            continue
        write_clips("aware", bcond, rows)
        final_rows = _read(OUT_CLIPS / f"aware__{cond}.csv")
        st["acc_diff_bestval_minus_final_paired"] = _paired_diff(rows, final_rows)
        st["final_checkpoint"] = {k: block[key_of[cond]].get(k) for k in ("acc_mean", "tpr_fpr_1e3", "visqol_mean", "secs_mean")}
        best[key_of[cond]] = st
    if best:
        extra["_fastspeech2_best_val_checkpoint"] = best
    # comparison with the archived 2,000-clip-subset run
    old_json = BACKUP_2K / "summary_accuracy_and_quality.json"
    if old_json.exists():
        old = json.loads(old_json.read_text())["AWARE"]
        cmp_ = {}
        for cond in ADAPTIVE:
            key = key_of[cond]
            new, o = block[key], old.get(key, {})
            if new.get("status") == "not_run" or not o:
                continue
            fields = ("acc_mean", "acc_std", "tpr_fpr_1e3", "visqol_mean", "secs_mean", "num_clips", "null_same_attack_acc_mean")
            entry = {"train_2000_subset": {f: o.get(f) for f in fields}, "train_12600_full": {f: new.get(f) for f in fields}}
            entry["acc_diff_full_minus_2000_paired"] = _paired_diff(
                _read(OUT_CLIPS / f"aware__{cond}.csv"), _read(BACKUP_2K / "per_clip_logs" / f"aware__{cond}.csv"))
            for tag in ("train_2000_subset", "train_12600_full"):
                e = entry[tag]
                if e["acc_mean"] is not None and e["null_same_attack_acc_mean"] is not None:
                    e["acc_above_null"] = _round(e["acc_mean"] - e["null_same_attack_acc_mean"])
            cmp_[key] = entry
        if cmp_:
            extra["_adaptive_2000clip_subset_comparison"] = cmp_
    return extra


def main():
    ref_dur = ref_durations()
    summary = {"_meta": {
        "accuracy_scale": "bit accuracy in [0,1]; chance = 0.5 for an unbiased decoder",
        "tpr_fpr_1e3": {
            "RobustDNN": {"rule": "bits_correct >= 292 of 512", "nominal_binomial_fpr": C.binom_tail(512, 292)},
            "AWARE": {"rule": "bits_correct >= 18 of 20", "nominal_binomial_fpr": C.binom_tail(20, 18)},
        },
        "quality_reference": "clean LJSpeech utterance (ViSQOL speech mode via scripts/benchmark_utils.compute_visqol; "
                             "SECS = Resemblyzer cosine similarity)",
        "std": "population standard deviation (ddof=0) over clips",
        "validity_gate": {"min_duration_s": MIN_DURATION_S, "min_rms": MIN_RMS, "min_secs": MIN_SECS_REASONABLE,
                          "max_duration_ratio_vs_reference": MAX_DURATION_RATIO},
        "null_values": "a null metric / status 'not_run' means the setting was not produced; nothing is imputed",
    }}
    excel = []
    for method, label in METHODS.items():
        wm_rows = merge_condition(method, "wm_only", ref_dur)
        clean_rows = merge_condition(method, "clean_unwatermarked", ref_dur)
        wm = stats(wm_rows, method)
        clean = stats(clean_rows, method, with_quality=False)
        if wm_rows:
            write_clips(method, "wm_only", wm_rows)
        if clean_rows:
            write_clips(method, "clean_unwatermarked", clean_rows)
        block = {}
        block["_wm_only"] = wm or {"status": "not_run"}
        block["_clean_unwatermarked"] = ({
            "acc_mean": clean["acc_mean"], "acc_std": clean["acc_std"], "acc_max": clean["acc_max"],
            "num_clips": clean["num_clips"],
            "false_positives_at_threshold": int(round(clean["tpr_fpr_1e3"] * clean["num_clips"])),
            "empirical_fpr_at_threshold": clean["tpr_fpr_1e3"],
        } if clean else {"status": "not_run"})
        acc_row, tpr_row, std_row, n_row, null_row, nulldet_row = [], [], [], [], [], []
        vis_row = [wm["visqol_mean"] if wm else None]
        secs_row = [wm["secs_mean"] if wm else None]
        for cond, key in SETTINGS:
            rows = merge_condition(method, cond, ref_dur)
            st = stats(rows, method)
            if st is None:
                block[key] = {"status": "not_run", "acc_mean": None, "acc_std": None, "tpr_fpr_1e3": None,
                              "visqol_mean": None, "secs_mean": None, "num_clips": 0,
                              "clean_wm_only_acc": wm["acc_mean"] if wm else None}
                for r in (acc_row, tpr_row, std_row, n_row, vis_row, secs_row, null_row, nulldet_row):
                    r.append(None)
                continue
            write_clips(method, cond, rows)
            st["status"] = "complete" if st["num_clips"] == N_EXPECTED else "partial"
            st["clean_wm_only_acc"] = wm["acc_mean"] if wm else None
            st["clean_unwatermarked_acc"] = clean["acc_mean"] if clean else None
            st.update(null_control(method, cond))
            block[key] = st
            acc_row.append(st["acc_mean"]); tpr_row.append(st["tpr_fpr_1e3"]); std_row.append(st["acc_std"])
            n_row.append(st["num_clips"]); vis_row.append(st.get("visqol_mean")); secs_row.append(st.get("secs_mean"))
            null_row.append(st.get("null_same_attack_acc_mean")); nulldet_row.append(st.get("null_same_attack_detect_rate"))
        summary[label] = block
        wm_acc = wm["acc_mean"] if wm else None
        excel.append(["AI-induced_distortion_accuracy", label, "Acc", wm_acc] + acc_row)
        excel.append(["AI-induced_distortion_accuracy (extra)", label, "Acc std", wm["acc_std"] if wm else None] + std_row)
        excel.append(["AI-induced_distortion_accuracy (extra)", label, "TPR @ nominal FPR<=1e-3",
                      wm["tpr_fpr_1e3"] if wm else None] + tpr_row)
        excel.append(["AI-induced_distortion_accuracy (extra)", label, "num clips", wm["num_clips"] if wm else None] + n_row)
        excel.append(["AI-induced_distortion_accuracy (extra)", label, "Acc of NON-watermarked audio after same attack (null)",
                      clean["acc_mean"] if clean else None] + null_row)
        excel.append(["AI-induced_distortion_accuracy (extra)", label, "Detection rate of NON-watermarked audio after same attack (empirical FPR)",
                      clean["tpr_fpr_1e3"] if clean else None] + nulldet_row)
        excel.append(["AI-induced_quality", label, "ViSQOL"] + vis_row)
        excel.append(["AI-induced_quality", label, "SECS"] + secs_row)
        excel.append(["AI-induced_quality", label, "MUSHRA (human listening test - not measured)"] + [None] * 13)

    summary["AWARE"].update(aware_full_split_extras(summary["AWARE"], ref_dur))
    recheck = {key: null_control("robustdnn", cond, tag="null12600") for cond, key in SETTINGS if cond in ADAPTIVE}
    if any(v["null_same_attack_num_clips"] for v in recheck.values()):
        summary["RobustDNN"]["_null_control_recheck_on_aware12600_outputs"] = {
            "note": "RobustDNN detector on the AWARE attack outputs of the full-split rerun (never carried the RobustDNN "
                    "watermark). Supplementary only: the null_same_attack_* fields of the 6 adaptive RobustDNN settings "
                    "above are unchanged and were decoded from the archived 2,000-clip-subset AWARE outputs.",
            **recheck}
    summary["_embedding_latency"] = latency_summary()
    C.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with open(C.RESULT_DIR / "summary_accuracy_and_quality.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    with open(C.RESULT_DIR / "embedding_latency_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary["_embedding_latency"], fh, indent=2)
    with open(C.RESULT_DIR / "summary_rows_for_excel.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sheet", "method", "metric", "WM Only"] + [key for _c, key in SETTINGS])
        for row in excel:
            w.writerow(["" if v is None else v for v in row])

    for label in METHODS.values():
        b = summary[label]
        print(f"== {label}  wm_only acc {b['_wm_only'].get('acc_mean')}  clean {b['_clean_unwatermarked']}")
        for _c, key in SETTINGS:
            s = b[key]
            print(f"  {key:22s} {s['status']:9s} n {s['num_clips']:3d} acc {s['acc_mean']} +- {s['acc_std']} "
                  f"tpr {s['tpr_fpr_1e3']} visqol {s['visqol_mean']} secs {s['secs_mean']} invalid {s.get('num_invalid_clips')} {s.get('invalid_reasons', '')}"
                  f" | null acc {s.get('null_same_attack_acc_mean')} det {s.get('null_same_attack_detect_rate')}")


if __name__ == "__main__":
    main()
