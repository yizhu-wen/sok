"""
Interactive Gradio demo for the audio-watermarking robustness benchmark.

Workflow
  01 Input      upload or record one clip (or pick an example).
  02 Watermark  select one, several, or all methods; optionally edit the
                payload bits per method (bit-length constraints are enforced);
                embed, then listen to each watermarked output + spectrogram.
  03 Attack     select digital-level distortions (each selected type applies
                all of its settings by default; individual settings can be
                toggled).
  04 Results    per-method survival summary, a per-clip table (bit recovery,
                SI-SNR, ViSQOL, verdict, decoded bits; "None" when a method
                cannot decode anything), and a clean / watermarked / attacked
                listening comparison.

Run:  python demo/app.py       (inside the Docker image this is the CMD)
"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf

DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR))

import eval_utils as eu  # noqa: E402
import methods as wm  # noqa: E402
import ui  # noqa: E402

import gradio as gr  # noqa: E402
import librosa  # noqa: E402
import pandas as pd  # noqa: E402

TMP_ROOT = Path(os.environ.get("SOK_DEMO_TMPDIR",
                               os.path.join(tempfile.gettempdir(), "sok_demo")))
TMP_ROOT.mkdir(parents=True, exist_ok=True)

REGISTRY = wm.REGISTRY
METHOD_NAMES = [m.name for m in REGISTRY]
AVAILABLE_NAMES = [m.name for m in REGISTRY if m.unavailable_reason is None]
KIND_BY_NAME = {m.name: m.kind for m in REGISTRY}
AI_METHODS = [m for m in REGISTRY if m.kind.lower().startswith("ai")]
TRAD_METHODS = [m for m in REGISTRY if m not in AI_METHODS]
# AWARE optimizes a perturbation per clip and takes minutes on CPU, so it is
# offered but not pre-selected.
SLOW_METHODS = {"AWARE"}
DEFAULT_SELECTED = [n for n in AVAILABLE_NAMES if n not in SLOW_METHODS]

DIST_KEYS = list(eu.DIGITAL_DISTORTIONS)
# Chip labels carry the number of attack settings each type contributes,
# e.g. "Pitch shift (cents) · 10".  CHOICE_TO_KEY maps back.
DIST_CHOICE_LABELS = {
    k: f"{eu.DISTORTION_LABELS[k]} · {len(v)}"
    for k, v in eu.DIGITAL_DISTORTIONS.items()
}
CHOICE_TO_KEY = {v: k for k, v in DIST_CHOICE_LABELS.items()}
DIST_LABELS = list(DIST_CHOICE_LABELS.values())
DEFAULT_DISTS = [DIST_CHOICE_LABELS["pitch_shift"]]
TOTAL_SETTINGS = sum(len(v) for v in eu.DIGITAL_DISTORTIONS.values())

MAX_EVAL_JOBS = int(os.environ.get("SOK_DEMO_MAX_JOBS", "1200"))

RESULT_HEADERS = ["Method", "Attack", "Setting", "Bit recovery", "SI-SNR (dB)",
                  "ViSQOL", "Verdict", "Decoded bits"]
VERDICT_SURVIVED = "Survived"
VERDICT_REMOVED = "Removed"
VERDICT_DEGRADED = "Removed · degraded"


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _new_session_dir() -> Path:
    return Path(tempfile.mkdtemp(dir=TMP_ROOT, prefix="session_"))


def _write_wav(path: Path, y: np.ndarray, sr: int) -> str:
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1.0:  # keep the player from clipping loud classic-method output
        y = y / peak
    sf.write(str(path), y.astype(np.float32), sr, subtype="FLOAT")
    return str(path)


def _isnum(v) -> bool:
    return v is not None and not (isinstance(v, float) and v != v)


def _fmt(v, digits=3):
    return f"{v:.{digits}f}" if _isnum(v) else "n/a"


def _decoded_str(decoded) -> str:
    if decoded is None:
        return "None"
    return wm.bits_to_str(np.asarray(decoded).astype(int).ravel())


def _short_bits(s: str, limit: int = 40) -> str:
    return s if len(s) <= limit else f"{s[:limit]}… ({len(s)} bits)"


def _verdict(rec, visqol) -> str:
    if _isnum(rec) and rec >= ui.SURVIVE_ACC:
        return VERDICT_SURVIVED
    if _isnum(visqol) and visqol < ui.QUALITY_VISQOL:
        return VERDICT_DEGRADED
    return VERDICT_REMOVED


def _make_example_wav() -> str:
    """Synthesize a small clean melody so the demo has a music example."""
    path = TMP_ROOT / "example_melody.wav"
    if path.exists():
        return str(path)
    sr, dur = 16000, 8.0
    t = np.arange(int(sr * dur)) / sr
    notes = [220.0, 277.18, 329.63, 440.0, 329.63, 277.18, 246.94, 220.0]
    seg = len(t) // len(notes)
    y = np.zeros_like(t, dtype=np.float64)
    for i, f0 in enumerate(notes):
        sl = slice(i * seg, (i + 1) * seg)
        tt = t[sl] - t[sl][0]
        env = np.minimum(1.0, tt * 30) * np.exp(-tt * 1.5)
        for h, amp in ((1, 1.0), (2, 0.5), (3, 0.25), (4, 0.12)):
            y[sl] += amp * env * np.sin(2 * np.pi * f0 * h * tt)
    y += 0.003 * np.random.RandomState(0).randn(len(y))
    y = 0.6 * y / np.max(np.abs(y))
    sf.write(str(path), y.astype(np.float32), sr)
    return str(path)


def _examples() -> list[list[str]]:
    out = []
    speech = DEMO_DIR / "examples" / "librispeech_6930-75918-0015.wav"
    if speech.exists():
        out.append([str(speech)])
    try:
        out.append([_make_example_wav()])
    except Exception:
        traceback.print_exc()
    return out


def _method_choices(methods):
    """(label, value) chips; unavailable methods stay visible but say why."""
    return [(m.name if m.unavailable_reason is None else f"{m.name} · unavailable",
             m.name) for m in methods]


# ─── Step 02: embed ───────────────────────────────────────────────────────────

def do_embed(audio_path, ai_names, trad_names, visqol_mode, *bit_texts,
             progress=gr.Progress()):
    selected_names = list(ai_names or []) + list(trad_names or [])
    n_out = len(REGISTRY)
    hidden = [gr.update(visible=False), gr.update(value=""),
              gr.update(value=None), gr.update(value=None)]

    def _all_hidden(status, state):
        return [status, state] + hidden * n_out

    if not audio_path:
        return _all_hidden(ui.note("warn", "Upload or record an audio clip "
                                           "in step 01 first."), None)
    if not selected_names:
        return _all_hidden(ui.note("warn", "Select at least one watermark "
                                           "method."), None)

    stem = Path(audio_path).stem
    try:
        y, sr = eu.load_audio_clipped(audio_path, stem=stem)
    except Exception as e:
        return _all_hidden(ui.note("warn", f"Could not read the audio: "
                                           f"{ui.esc(e)}"), None)

    session_dir = _new_session_dir()
    state = {"orig_y": y, "orig_sr": sr, "stem": stem,
             "visqol_mode": visqol_mode, "session_dir": str(session_dir),
             "wm": {}, "play_map": {}}
    state["orig_wav"] = _write_wav(session_dir / "original.wav", y, sr)
    # Rendered once here so the comparison view can show it without recomputing.
    try:
        state["orig_spec"] = eu.spectrogram_png(
            y, sr, f"Original ({sr} Hz)", str(session_dir / "original.png"))
    except Exception:
        state["orig_spec"] = None

    per_method_updates = []
    ok, failed = [], []
    todo = [m for m in REGISTRY if m.name in selected_names]
    done = 0
    progress(0.0, desc="Loading models / embedding…")

    for m in REGISTRY:
        if m.name not in selected_names:
            per_method_updates += hidden
            continue
        if m.unavailable_reason:
            body = ui.note("warn", f"Unavailable in this environment: "
                                   f"{ui.esc(m.unavailable_reason)}")
            per_method_updates += [
                gr.update(visible=True),
                gr.update(value=ui.method_card(m.name, m.kind, body)),
                gr.update(value=None, visible=False),
                gr.update(value=None, visible=False)]
            failed.append(m.name)
            done += 1
            continue
        try:
            bits = m.validate_bits(bit_texts[REGISTRY.index(m)])
            progress(done / max(len(todo), 1), desc=f"Embedding with {m.name}…")
            y_wm, sr_wm = m.embed(y, sr, bits)
            y_wm = np.asarray(y_wm, dtype=np.float32)

            ref = librosa.resample(y, orig_sr=sr, target_sr=sr_wm) \
                if sr != sr_wm else y
            ref_a, wm_a = eu.align_lengths(ref, y_wm)
            si = eu.compute_si_snr(ref_a, wm_a)

            clean_decoded = m.decode(y_wm, sr_wm, len(bits))
            clean_rec = eu.bit_recovery(bits, clean_decoded)

            wav_path = _write_wav(session_dir / f"{m.key}_watermarked.wav",
                                  y_wm, sr_wm)
            png_path = eu.spectrogram_png(
                y_wm, sr_wm, f"{m.name} watermarked ({sr_wm} Hz)",
                str(session_dir / f"{m.key}_watermarked.png"))

            body = ui.metric_strip([
                ("Payload", f"{len(bits)} bits", ""),
                ("SI-SNR vs. original", f"{si:.2f} dB", ""),
                ("Clean bit recovery", f"{clean_rec:.3f}",
                 ui.acc_tone(clean_rec)),
                ("Sample rate", f"{sr_wm / 1000:g} kHz", ""),
            ]) + ui.payload_line("embedded", wm.bits_to_str(bits)) \
               + ui.payload_line("decoded ", _decoded_str(clean_decoded))
            per_method_updates += [gr.update(visible=True),
                                   gr.update(value=ui.method_card(m.name, m.kind, body)),
                                   gr.update(value=wav_path, visible=True),
                                   gr.update(value=png_path, visible=True)]
            state["wm"][m.key] = {"name": m.name, "kind": m.kind, "bits": bits,
                                  "y": y_wm, "sr": sr_wm, "spec": png_path,
                                  "wav": wav_path, "si": si,
                                  "clean_rec": clean_rec}
            ok.append(m.name)
        except Exception as e:
            traceback.print_exc()
            body = ui.note("warn", f"Embedding failed: {ui.esc(e)}")
            per_method_updates += [
                gr.update(visible=True),
                gr.update(value=ui.method_card(m.name, m.kind, body)),
                gr.update(value=None, visible=False),
                gr.update(value=None, visible=False)]
            failed.append(m.name)
        done += 1

    dur = len(y) / sr
    clip = (f"Input: {dur:.1f} s at {sr} Hz "
            f"(clips are cut to {eu.MAX_AUDIO_DURATION:.0f} s).")
    if ok:
        msg = (f"<b>Embedded with {len(ok)} method{'s' if len(ok) != 1 else ''}:"
               f"</b> {ui.esc(', '.join(ok))}. {clip}")
        if failed:
            msg += f" Failed or unavailable: {ui.esc(', '.join(failed))}."
        status = ui.note("ok", msg + " Continue with step 03.")
    else:
        status = ui.note("warn", f"<b>No method embedded successfully.</b> "
                                 f"Failed or unavailable: "
                                 f"{ui.esc(', '.join(failed))}. {clip}")
    return [status, state if ok else None] + per_method_updates


# ─── Step 03/04: distort + evaluate ───────────────────────────────────────────

def _styled_results(rows):
    df = pd.DataFrame(rows, columns=RESULT_HEADERS)

    def _style(frame):
        css = pd.DataFrame("", index=frame.index, columns=frame.columns)
        for i, v in frame["Verdict"].items():
            if v == VERDICT_SURVIVED:
                css.at[i, "Verdict"] = f"background-color: {ui.LIME}; font-weight: 600"
            elif v == VERDICT_REMOVED:
                css.at[i, "Verdict"] = "background-color: #fde2d6; color: #9a3412; font-weight: 600"
            elif v == VERDICT_DEGRADED:
                css.at[i, "Verdict"] = "color: #66645f"
        for i, v in frame["Bit recovery"].items():
            try:
                acc = float(v)
            except ValueError:
                continue
            css.at[i, "Bit recovery"] = ("font-weight: 600" if acc >= ui.SURVIVE_ACC
                                         else "color: #c2410c; font-weight: 600")
        return css

    return df.style.apply(_style, axis=None)


def _summary_stats(records, state):
    order = [info["name"] for info in state["wm"].values()]
    stats = []
    for name in order:
        rs = [r for r in records if r["name"] == name]
        if not rs:
            continue
        accs = [r["rec"] for r in rs if _isnum(r["rec"])]
        stats.append({
            "name": name, "kind": KIND_BY_NAME.get(name, ""), "n": len(rs),
            "survived": sum(r["verdict"] == VERDICT_SURVIVED for r in rs),
            "removed_q": sum(r["verdict"] == VERDICT_REMOVED and _isnum(r["visqol"])
                             for r in rs),
            "removed_d": sum(r["verdict"] == VERDICT_DEGRADED
                             or (r["verdict"] == VERDICT_REMOVED
                                 and not _isnum(r["visqol"])) for r in rs),
            "mean_acc": float(np.mean(accs)) if accs else 0.0,
        })
    return stats


def do_evaluate(state, selected_dist_labels, *setting_lists,
                progress=gr.Progress()):
    empty = (gr.update(value=""), gr.update(value=None))
    no_play = gr.update(choices=[], value=None)
    if not state or not state.get("wm"):
        return (ui.note("warn", "Embed watermarks first (step 02)."),
                *empty, no_play, state, gr.update(), gr.update())
    if not selected_dist_labels:
        return (ui.note("warn", "Select at least one attack type."),
                *empty, no_play, state, gr.update(), gr.update())

    jobs = []
    for key in state["wm"]:
        for label in selected_dist_labels:
            dkey = CHOICE_TO_KEY[label]
            chosen = set(setting_lists[DIST_KEYS.index(dkey)] or [])
            for s in eu.DIGITAL_DISTORTIONS[dkey]:
                if str(s) in chosen:
                    jobs.append((key, dkey, s))
    if not jobs:
        return (ui.note("warn", "The selected attack types have no settings "
                                "ticked. Open <b>Attack settings</b> above."),
                *empty, no_play, state, gr.update(), gr.update())
    if len(jobs) > MAX_EVAL_JOBS:
        return (ui.note("warn", f"{len(jobs)} evaluations requested, above the "
                                f"cap of {MAX_EVAL_JOBS}. Deselect some methods, "
                                f"attack types or settings (or raise "
                                f"<code>SOK_DEMO_MAX_JOBS</code>)."),
                *empty, no_play, state, gr.update(), gr.update())

    session_dir = Path(state["session_dir"])
    orig_y, orig_sr = state["orig_y"], state["orig_sr"]
    visqol_mode = state.get("visqol_mode", "speech")
    ref_cache = {}
    rows, records, play_map = [], [], {}

    for i, (mkey, dkey, setting) in enumerate(jobs):
        info = state["wm"][mkey]
        method = next(m for m in REGISTRY if m.key == mkey)
        y_wm, sr_wm, bits = info["y"], info["sr"], info["bits"]
        label = eu.DISTORTION_LABELS[dkey]
        progress(i / len(jobs),
                 desc=f"[{i + 1}/{len(jobs)}] {info['name']} · {label} = {setting}")
        try:
            y_d = eu.apply_distortion(y_wm, sr_wm, dkey, setting,
                                      stem=f"{state['stem']}:{mkey}")
            y_d = np.asarray(y_d, dtype=np.float32)

            try:
                decoded = method.decode(y_d, sr_wm, len(bits))
            except Exception:
                decoded = None
            rec = eu.bit_recovery(bits, decoded)

            if sr_wm not in ref_cache:
                ref_cache[sr_wm] = librosa.resample(
                    orig_y, orig_sr=orig_sr, target_sr=sr_wm) \
                    if orig_sr != sr_wm else orig_y
            ref_a, deg_a = eu.align_lengths(ref_cache[sr_wm], y_d)
            si = eu.compute_si_snr(ref_a, deg_a)
            visqol = eu.compute_visqol(ref_a, deg_a, sr_wm, mode=visqol_mode)
            verdict = _verdict(rec, visqol)

            slug = eu.bu.setting_label(setting)
            wav_path = _write_wav(
                session_dir / f"{mkey}__{dkey}__{slug}.wav", y_d, sr_wm)
            play_key = f"{info['name']} · {label} = {setting}"
            dec_str = _decoded_str(decoded)
            play_map[play_key] = {"wav": wav_path, "mkey": mkey, "rec": rec,
                                  "si": si, "visqol": visqol, "verdict": verdict,
                                  "decoded": dec_str, "label": label,
                                  "setting": str(setting)}
            records.append({"name": info["name"], "rec": rec, "visqol": visqol,
                            "verdict": verdict})
            rows.append([info["name"], label, str(setting), _fmt(rec),
                         _fmt(si, 2), _fmt(visqol, 2), verdict,
                         _short_bits(dec_str)])
        except Exception as e:
            traceback.print_exc()
            rows.append([info["name"], label, str(setting), "n/a", "n/a",
                         "n/a", "Error", f"error: {e}"])

    state["play_map"] = play_map
    choices = list(play_map)
    status = ui.note(
        "ok",
        f"<b>Evaluated {len(jobs)} attacked clips</b> "
        f"({len(state['wm'])} method{'s' if len(state['wm']) != 1 else ''} × "
        f"the selected settings). A watermark survives when bit recovery is at "
        f"least {ui.SURVIVE_ACC:.2f}; a removal is quality-preserving when "
        f"ViSQOL stays at {ui.QUALITY_VISQOL:.0f} or above.")
    summary = ui.summary_cards(_summary_stats(records, state))
    # Open the comparison on the first removed clip, the most telling one.
    first = next((k for k, v in play_map.items()
                  if v["verdict"] != VERDICT_SURVIVED), choices[0] if choices else None)
    return (status, gr.update(value=summary), gr.update(value=_styled_results(rows)),
            gr.update(choices=choices, value=first), state,
            gr.update(visible=True), gr.update(visible=False))


def plan_summary(state, ai_names, trad_names, selected_dist_labels,
                 *setting_lists):
    """Live preview of how much work the current selection implies.

    After step 02 the count follows the methods that actually embedded (those
    are what step 03 evaluates); before it, the available selected methods.
    """
    if state and state.get("wm"):
        n_methods = len(state["wm"])
    else:
        n_methods = len([n for n in list(ai_names or []) + list(trad_names or [])
                         if n in AVAILABLE_NAMES])
    if not selected_dist_labels:
        return ui.note("info", f"No attack type selected. Pick at least one "
                               f"above ({len(DIST_LABELS)} types, "
                               f"{TOTAL_SETTINGS} settings in total).")
    per_type, n_settings = [], 0
    for label in selected_dist_labels:
        dkey = CHOICE_TO_KEY[label]
        chosen = setting_lists[DIST_KEYS.index(dkey)] or []
        total = len(eu.DIGITAL_DISTORTIONS[dkey])
        n_settings += len(chosen)
        if len(chosen) != total:
            per_type.append(f"{eu.DISTORTION_LABELS[dkey]} {len(chosen)}/{total}")
    if n_settings == 0:
        return ui.note("warn", "The selected attack types have <b>no settings"
                               "</b> ticked. Open <b>Attack settings</b> below.")
    return ui.plan_bar(len(selected_dist_labels), n_settings, n_methods,
                       n_methods * n_settings, MAX_EVAL_JOBS,
                       "; ".join(per_type))


def do_play(state, play_key):
    """Fill the three comparison cards: clean original → watermarked →
    attacked watermarked."""
    titles = ("Clean audio", "Watermarked audio", "Attacked audio")
    empty = [x for t in titles
             for x in [gr.update(value=ui.compare_head(t, "")),
                       gr.update(value=None), gr.update(value=None),
                       gr.update(value="")]]
    if not state or not play_key:
        return empty
    entry = state.get("play_map", {}).get(play_key)
    if not entry or not Path(entry["wav"]).exists():
        return empty
    wav_path = entry["wav"]

    # Attacked spectrogram: rendered on demand, then cached next to the wav.
    dist_png = wav_path + ".png"
    if not Path(dist_png).exists():
        try:
            y, sr = sf.read(wav_path)
            if y.ndim > 1:
                y = y.mean(axis=1)
            eu.spectrogram_png(y.astype(np.float32), sr,
                               f"Attacked: {play_key}", dist_png, dark=True)
        except Exception:
            traceback.print_exc()
            dist_png = None

    info = state.get("wm", {}).get(entry.get("mkey"), {})
    orig_sr = state.get("orig_sr", 0)
    dur = len(state.get("orig_y", [])) / orig_sr if orig_sr else 0.0

    def _existing(p):
        return p if p and Path(p).exists() else None

    clean = [
        gr.update(value=ui.compare_head(
            "Clean audio", f"Uploaded original · {dur:.1f} s at {orig_sr / 1000:g} kHz")),
        gr.update(value=_existing(state.get("orig_wav"))),
        gr.update(value=_existing(state.get("orig_spec"))),
        gr.update(value=ui.metric_strip([("Role", "Reference", "")])),
    ]
    wmk = [
        gr.update(value=ui.compare_head(
            "Watermarked audio", f"{info.get('name', '')} applied to the original")),
        gr.update(value=_existing(info.get("wav"))),
        gr.update(value=_existing(info.get("spec"))),
        gr.update(value=ui.metric_strip([
            ("Bit recovery", _fmt(info.get("clean_rec")),
             ui.acc_tone(info.get("clean_rec"))),
            ("SI-SNR", f"{_fmt(info.get('si'), 2)} dB", ""),
        ])),
    ]
    dist = [
        gr.update(value=ui.compare_head(
            "Attacked audio", f"{entry['label']} = {entry['setting']}")),
        gr.update(value=wav_path),
        gr.update(value=_existing(dist_png)),
        gr.update(value=ui.metric_strip([
            ("Bit recovery", _fmt(entry["rec"]), ui.acc_tone(entry["rec"])),
            ("SI-SNR", f"{_fmt(entry['si'], 2)} dB", ""),
            ("ViSQOL", _fmt(entry["visqol"], 2), ""),
            ("Verdict", entry["verdict"],
             "good" if entry["verdict"] == VERDICT_SURVIVED else "bad"),
        ]) + ui.payload_line("decoded", entry["decoded"], limit=96)),
    ]
    return clean + wmk + dist


# ─── UI ───────────────────────────────────────────────────────────────────────

WAVEFORM = gr.WaveformOptions(waveform_color="#b9b6ad",
                              waveform_progress_color=ui.INK,
                              show_recording_waveform=True)


def build_app() -> gr.Blocks:
    unavailable = [m for m in REGISTRY if m.unavailable_reason]
    with gr.Blocks(title="Audio Watermark Robustness · Interactive Demo",
                   theme=ui.build_theme(), css=ui.CSS,
                   js=ui.FORCE_LIGHT_JS) as demo:
        gr.HTML(ui.topbar())
        gr.HTML(ui.hero(len(REGISTRY), len(DIST_LABELS), TOTAL_SETTINGS))
        session = gr.State()

        # ── 01 Input ────────────────────────────────────────────────────────
        with gr.Column(elem_classes=["step"], elem_id="step-input"):
            gr.HTML(ui.step_head(
                "01", "Input", "Load a clip.",
                "Upload or record one clip; anything longer than "
                f"{eu.MAX_AUDIO_DURATION:.0f} s is cut, exactly as in the "
                "benchmark. Pick the ViSQOL mode that matches the content."))
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    audio_in = gr.Audio(label="Input audio", type="filepath",
                                        sources=["upload", "microphone"],
                                        waveform_options=WAVEFORM)
                with gr.Column(scale=2):
                    visqol_mode = gr.Radio(
                        [("Speech · 16 kHz", "speech"), ("Music · 48 kHz", "audio")],
                        value="speech", label="ViSQOL mode",
                        elem_classes=["segmented"])
                    examples = _examples()
                    if examples:
                        gr.Examples(examples, inputs=[audio_in],
                                    label="Examples: LibriSpeech speech, "
                                          "synthetic melody")

        # ── 02 Watermark ────────────────────────────────────────────────────
        with gr.Column(elem_classes=["step"], elem_id="step-watermark"):
            gr.HTML(ui.step_head(
                "02", "Watermark", "Choose the watermarks.",
                "Each method embeds its default benchmark payload. Timbre, "
                "AWARE and RobustDNN run in isolated worker environments; "
                "AWARE optimizes every clip and takes minutes on CPU, so it "
                "is not pre-selected."))
            with gr.Row(equal_height=False):
                ai_sel = gr.CheckboxGroup(
                    choices=_method_choices(AI_METHODS),
                    value=[m.name for m in AI_METHODS
                           if m.name in DEFAULT_SELECTED],
                    label=f"AI-based · {len(AI_METHODS)}",
                    elem_classes=["chips"])
                trad_sel = gr.CheckboxGroup(
                    choices=_method_choices(TRAD_METHODS),
                    value=[m.name for m in TRAD_METHODS
                           if m.name in DEFAULT_SELECTED],
                    label=f"Traditional · {len(TRAD_METHODS)}",
                    elem_classes=["chips"])
            with gr.Row(elem_classes=["chip-row"]):
                all_methods_btn = gr.Button("Select all", size="sm")
                no_methods_btn = gr.Button("Clear", size="sm")
            if unavailable:
                gr.HTML(ui.note("info", "Unavailable here: " + "; ".join(
                    f"<b>{ui.esc(m.name)}</b> ({ui.esc(m.unavailable_reason)})"
                    for m in unavailable) + ". The Docker image installs all ten."))

            with gr.Accordion("Payload bits per method (defaults match the "
                              "paper benchmark)", open=False):
                bit_boxes = []
                for m in REGISTRY:
                    bit_boxes.append(gr.Textbox(
                        label=f"{m.name} · {m.bits_help}", value=m.default_bits,
                        info=("fixed length" if m.fixed_bits
                              else "variable length within the allowed range")))

            with gr.Row(elem_classes=["cta"]):
                embed_btn = gr.Button("Embed watermarks  →", variant="primary",
                                      size="lg")
            embed_status = gr.HTML()

            method_groups, method_mds, method_audios, method_imgs = [], [], [], []
            for m in REGISTRY:
                with gr.Column(visible=False, elem_classes=["wm-card"]) as grp:
                    md = gr.HTML()
                    with gr.Row(equal_height=True):
                        au = gr.Audio(label="Watermarked audio", type="filepath",
                                      interactive=False, waveform_options=WAVEFORM)
                        im = gr.Image(label="Spectrogram", type="filepath",
                                      interactive=False, show_label=False,
                                      show_download_button=False,
                                      show_fullscreen_button=True,
                                      elem_classes=["spec"])
                method_groups.append(grp)
                method_mds.append(md)
                method_audios.append(au)
                method_imgs.append(im)

        # ── 03 Attack ───────────────────────────────────────────────────────
        with gr.Column(elem_classes=["step"], elem_id="step-attack"):
            gr.HTML(ui.step_head(
                "03", "Attack", "Apply removal attacks.",
                "Digital-level distortions with the benchmark's exact settings. "
                "Each selected type runs all of its settings unless you narrow "
                "them. Background noise and reverberation need external "
                "corpora and are left to the benchmark scripts."))
            dist_sel = gr.CheckboxGroup(
                choices=DIST_LABELS, value=DEFAULT_DISTS,
                label="Attack types · number of settings each",
                elem_classes=["chips"])
            with gr.Row(elem_classes=["chip-row"]):
                all_dist_btn = gr.Button("Select all", size="sm")
                no_dist_btn = gr.Button("Clear", size="sm")

            setting_groups = []
            with gr.Accordion(f"Attack settings: tick a subset to test fewer "
                              f"than all {TOTAL_SETTINGS}", open=False):
                with gr.Row(elem_classes=["chip-row"]):
                    all_set_btn = gr.Button("Tick every setting", size="sm")
                    no_set_btn = gr.Button("Untick every setting", size="sm")
                for key, settings in eu.DIGITAL_DISTORTIONS.items():
                    setting_groups.append(gr.CheckboxGroup(
                        choices=[str(s) for s in settings],
                        value=[str(s) for s in settings],
                        label=f"{eu.DISTORTION_LABELS[key]} · {len(settings)}",
                        elem_classes=["chips"]))

            plan_md = gr.HTML()
            with gr.Row(elem_classes=["cta"]):
                eval_btn = gr.Button("Run attacks and evaluate  →",
                                     variant="primary", size="lg")
            eval_status = gr.HTML()

        # ── 04 Results ──────────────────────────────────────────────────────
        with gr.Column(elem_classes=["step"], elem_id="step-results"):
            gr.HTML(ui.step_head(
                "04", "Results", "What survived?",
                f"Bit recovery ≥ {ui.SURVIVE_ACC:.2f} counts as surviving "
                "(20 % bit error, the paper's first-tier threshold). A removal "
                f"is quality-preserving when ViSQOL stays ≥ "
                f"{ui.QUALITY_VISQOL:.0f}."))
            results_empty = gr.HTML(ui.note(
                "info", "Results appear here after you run step 03."))
            with gr.Column(visible=False) as results_body:
                summary_html = gr.HTML()
                gr.HTML(ui.subhead("Every attacked clip",
                                   "measured against the uploaded original"))
                results_df = gr.Dataframe(
                    headers=RESULT_HEADERS, datatype=["str"] * len(RESULT_HEADERS),
                    interactive=False, wrap=True, show_label=False,
                    column_widths=["12%", "16%", "8%", "10%", "10%", "8%",
                                   "14%", "22%"],
                    elem_classes=["results-table"], max_height=520)

                gr.HTML(ui.subhead("Listen and compare",
                                   "clean → watermarked → attacked"))
                play_dd = gr.Dropdown(choices=[], label="Attacked clip",
                                      info="method · attack = setting")
                cmp_outputs = []
                with gr.Row(equal_height=False, elem_classes=["compare"]):
                    for cls, title in (("cmp-clean", "Clean audio"),
                                       ("cmp-wm", "Watermarked audio"),
                                       ("cmp-dist", "Attacked audio")):
                        with gr.Column(elem_classes=["cmp", cls], min_width=260):
                            head = gr.HTML(ui.compare_head(title, ""))
                            au = gr.Audio(type="filepath", interactive=False,
                                          show_label=False, waveform_options=WAVEFORM)
                            im = gr.Image(type="filepath", interactive=False,
                                          show_label=False, show_download_button=False,
                                          elem_classes=["spec"])
                            met = gr.HTML()
                        cmp_outputs += [head, au, im, met]

        gr.HTML(ui.footer())

        # ── wiring ──
        all_methods_btn.click(
            lambda: (gr.update(value=[m.name for m in AI_METHODS]),
                     gr.update(value=[m.name for m in TRAD_METHODS])),
            outputs=[ai_sel, trad_sel])
        no_methods_btn.click(lambda: (gr.update(value=[]), gr.update(value=[])),
                             outputs=[ai_sel, trad_sel])
        all_dist_btn.click(lambda: gr.update(value=DIST_LABELS), outputs=dist_sel)
        no_dist_btn.click(lambda: gr.update(value=[]), outputs=dist_sel)
        all_set_btn.click(
            lambda: [gr.update(value=[str(s) for s in v])
                     for v in eu.DIGITAL_DISTORTIONS.values()],
            outputs=setting_groups)
        no_set_btn.click(
            lambda: [gr.update(value=[]) for _ in eu.DIGITAL_DISTORTIONS],
            outputs=setting_groups)

        # Live "how much work is this?" preview.  .change also fires when the
        # select-all / clear buttons update these components programmatically.
        plan_triggers = [ai_sel, trad_sel, dist_sel] + setting_groups
        plan_inputs = [session] + plan_triggers
        for comp in plan_triggers:
            comp.change(plan_summary, inputs=plan_inputs, outputs=plan_md)
        demo.load(plan_summary, inputs=plan_inputs, outputs=plan_md)

        per_method_outputs = []
        for g, md, au, im in zip(method_groups, method_mds,
                                 method_audios, method_imgs):
            per_method_outputs += [g, md, au, im]
        embed_btn.click(
            do_embed,
            inputs=[audio_in, ai_sel, trad_sel, visqol_mode] + bit_boxes,
            outputs=[embed_status, session] + per_method_outputs,
        ).then(plan_summary, inputs=plan_inputs, outputs=plan_md)

        eval_btn.click(
            do_evaluate,
            inputs=[session, dist_sel] + setting_groups,
            outputs=[eval_status, summary_html, results_df, play_dd, session,
                     results_body, results_empty],
        ).then(  # populate the comparison view right away
            do_play, inputs=[session, play_dd], outputs=cmp_outputs)

        play_dd.change(do_play, inputs=[session, play_dd], outputs=cmp_outputs)
    return demo


def main():
    demo = build_app()
    demo.queue(default_concurrency_limit=1).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
        allowed_paths=[str(TMP_ROOT), str(DEMO_DIR / "examples")],
        show_error=True)


if __name__ == "__main__":
    main()
