"""Collect per-epoch validation losses of the adaptive fine-tunes from the Coqui trainer logs.

Writes results/ai_induced_missing_complete/training_curves.csv  (run, epoch, metric, value)
and prints a compact first/last summary per run for the report.
"""
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

LOGS = C.RESULT_DIR / "logs"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
METRIC = re.compile(r"\|\s*>\s*(avg_[A-Za-z0-9_]+):\s*([-0-9.eE+]+)")
STEP = re.compile(r"GLOBAL_STEP:\s*(\d+)")
KEEP = {
    "tacotron2": ["avg_decoder_loss", "avg_postnet_loss", "avg_stopnet_loss", "avg_align_error", "avg_loss"],
    "fastspeech2": ["avg_loss_spec", "avg_loss_dur", "avg_loss_pitch", "avg_loss_energy", "avg_loss_aligner", "avg_loss"],
    "hifigan": ["avg_loss_1", "avg_G_mse_fake_loss", "avg_D_mse_gan_loss"],
}

# "aware2k" = the archived first AWARE run (2,000-clip subset), kept for comparison.
BACKUP_LOGS = C.RESULT_DIR.parent / "ai_induced_missing_complete_aware2k_backup" / "logs"
rows, summary = [], []
for method in ("robustdnn", "aware", "aware2k"):
    for model, metrics in KEEP.items():
        log = LOGS / f"train_{model}_{method}.log"
        if method == "aware2k":
            log = BACKUP_LOGS / f"train_{model}_aware.log"
        if not log.exists():
            continue
        text = ANSI.sub("", log.read_text(errors="replace"))
        steps = [int(s) for s in STEP.findall(text)]
        series = {m: [] for m in metrics}
        for name, value in METRIC.findall(text):
            if name in series:
                series[name].append(float(value))
        for name, values in series.items():
            for epoch, v in enumerate(values):
                rows.append([f"{method}_{model}", epoch, name, f"{v:.6f}"])
        main = metrics[0]
        v = series[main]
        if v:
            summary.append(f"{method}_{model}: {len(v)} epochs, last logged step {max(steps) if steps else 'n/a'}, "
                           f"{main} first {v[0]:.4f} -> min {min(v):.4f} (epoch {v.index(min(v))}) -> last {v[-1]:.4f}; "
                           f"mean of last 5 epochs {sum(v[-5:]) / len(v[-5:]):.4f}")
out = C.RESULT_DIR / "training_curves.csv"
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["run", "epoch", "eval_metric", "value"])
    w.writerows(rows)
print("\n".join(summary))
print(f"wrote {out} ({len(rows)} rows)")
