#!/usr/bin/env python3
"""
Regenerate the 6 AI-induced accuracy radar charts of the paper directly from
accuracy.xlsx (sheet AI-induced_distortion_accuracy) for all 10 evaluated
open-source schemes (Timbre, AudioSeal, WavMark, SilentCipher, RobustDNN,
AWARE, FSVC, Patchwork, Norm-space, audiowmark).

    python scripts/plot_ai_radars.py [--xlsx accuracy.xlsx] [--out-dir results/figures/radar_charts]
"""

import argparse
import math
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openpyxl

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
XLSX_PATH = os.path.join(PROJECT_DIR, "accuracy.xlsx")
OUT_DIR = os.path.join(PROJECT_DIR, "results", "figures", "radar_charts")

# Clockwise from top: 6 AI-based schemes followed by 4 traditional schemes
METHODS = [
    "Timbre",
    "AudioSeal",
    "WavMark",
    "SilentCipher",
    "RobustDNN",
    "AWARE",
    "FSVC",
    "Patchwork",
    "Norm-space",
    "audiowmark",
]

COL_MAP = {
    "AdaIn-VC": 1,
    "FragmentVC": 2,
    "MediumVC": 3,
    "YourTTS VC": 4,
    "RVC": 5,
    "Tacotron2 G-Lim": 6,
    "Tacotron2 H-GAN": 7,
    "Tacotron2 H-GAN*": 8,
    "Fastspeech2 G-Lim": 9,
    "Fastspeech2 H-GAN": 10,
    "Fastspeech2 H-GAN*": 11,
    "YourTTS": 12,
}


def load_data():
    wb = openpyxl.load_workbook(XLSX_PATH, data_only=True)
    ws = wb["AI-induced_distortion_accuracy"]
    data = {}
    for row in ws.iter_rows(min_row=4, values_only=True):
        name = row[0]
        if name in METHODS:
            rec = {}
            for k, ci in COL_MAP.items():
                v = float(row[ci])
                if v > 1.5:
                    v = v / 100.0
                rec[k] = v
            data[name] = rec
    assert set(data.keys()) == set(METHODS), f"Missing methods: {set(METHODS) - set(data.keys())}"
    return data


def make_radar(data, series_specs, out_pdf):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.edgecolor"] = "#cccccc"
    plt.rcParams["axes.linewidth"] = 0.8

    N = len(METHODS)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig = plt.figure(figsize=(5.7, 4.9))
    ax = plt.subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=13.0, color="#222222")
    ax.set_rlabel_position(18.0)
    ax.yaxis.grid(True, color="#cccccc", linewidth=0.8)
    ax.xaxis.grid(True, color="#cccccc", linewidth=0.8)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([""] * N)

    for ang, label in zip(angles[:-1], METHODS):
        deg = (math.degrees(ang)) % 360
        if abs(deg - 0) < 1:
            ha, va, r_pad = "center", "bottom", 1.07
        elif abs(deg - 180) < 1:
            ha, va, r_pad = "center", "top", 1.08
        elif 0 < deg < 180:
            ha = "left"
            va = "bottom" if deg < 65 else ("top" if deg > 115 else "center")
            r_pad = 1.07 if 65 <= deg <= 115 else 1.09
        else:
            ha = "right"
            va = "top" if deg < 245 else ("bottom" if deg > 295 else "center")
            r_pad = 1.07 if 245 <= deg <= 295 else 1.09
        ax.text(ang, r_pad, label, size=14.8, ha=ha, va=va, color="#111111")

    for label, col_key, color in series_specs:
        vals = [data[m][col_key] for m in METHODS]
        vals += vals[:1]
        ax.plot(angles, vals, color=color, linewidth=1.6, marker="x", markersize=5.2, label=label)
        ax.fill(angles, vals, color=color, alpha=0.22)

    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.17),
        ncol=min(len(series_specs), 2),
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=11.5,
        handlelength=1.5,
        columnspacing=0.9,
        borderpad=0.35,
    )

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, out_pdf)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {out_path}")


def main():
    global XLSX_PATH, OUT_DIR
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--xlsx", default=XLSX_PATH)
    parser.add_argument("--out-dir", default=OUT_DIR)
    args = parser.parse_args()
    XLSX_PATH, OUT_DIR = args.xlsx, args.out_dir
    os.makedirs(OUT_DIR, exist_ok=True)
    data = load_data()
    charts = [
        (
            "vc_zeroshot_radar_chart.pdf",
            [
                ("AdaIN-VC", "AdaIn-VC", "#1f4fff"),
                ("MediumVC", "MediumVC", "#1a8a2e"),
                ("YourTTS-VC", "YourTTS VC", "#e02424"),
            ],
        ),
        (
            "vc_fewshot_radar_chart.pdf",
            [
                ("FragmentVC", "FragmentVC", "#1f4fff"),
                ("RVC", "RVC", "#1a8a2e"),
            ],
        ),
        (
            "yourtts_radar_chart.pdf",
            [
                ("YourTTS", "YourTTS", "#3b4fff"),
            ],
        ),
        (
            "g_lim_radar_chart.pdf",
            [
                ("G-Lim FastSpeech2", "Fastspeech2 G-Lim", "#3b4fff"),
                ("G-Lim Tacotron2", "Tacotron2 G-Lim", "#2e8b57"),
            ],
        ),
        (
            "h_gan_radar_chart.pdf",
            [
                ("H-GAN FastSpeech2", "Fastspeech2 H-GAN", "#3b4fff"),
                ("H-GAN Tacotron2", "Tacotron2 H-GAN", "#2e8b57"),
            ],
        ),
        (
            "h_gan_star_radar_chart.pdf",
            [
                ("H-GAN* FastSpeech2", "Fastspeech2 H-GAN*", "#3b4fff"),
                ("H-GAN* Tacotron2", "Tacotron2 H-GAN*", "#2e8b57"),
            ],
        ),
    ]
    for fname, specs in charts:
        make_radar(data, specs, fname)


if __name__ == "__main__":
    main()
