"""
Visual layer of the Gradio demo: theme, stylesheet, and small HTML builders.

Design language: warm paper background, near-black ink, one blue accent with
an orange underline, pill buttons, 28 px section panels and 16 px cards.
Visual hierarchy, top to bottom:

  1. top bar         - wordmark + step navigation
  2. hero            - one display headline + three key numbers
  3. step panels     - numbered sections (01 input ... 04 results)
  4. cards           - white cards inside each panel
  5. metric strips   - small uppercase labels over tabular values

Kept separate from app.py so the callbacks stay readable.
"""
from __future__ import annotations

import html

import gradio as gr

# ─── Design tokens ────────────────────────────────────────────────────────────

INK = "#0b0b0b"
MUTED = "#66645f"
PAPER = "#f7f6f2"
PANEL = "#efeee9"
LINE = "rgba(11, 11, 11, .13)"
BLUE = "#445de1"
ORANGE = "#f06f3c"
LIME = "#d8f271"
LAVENDER = "#ddd8ff"
NIGHT = "#121212"

SURVIVE_ACC = 0.80   # Tier-1 survival threshold used in the paper (20 % BER)
QUALITY_VISQOL = 3.0  # "Fair" MOS: removal counts as quality-preserving


def build_theme() -> gr.themes.Base:
    font = [gr.themes.GoogleFont("Inter"), "ui-sans-serif", "-apple-system",
            "system-ui", "Segoe UI", "sans-serif"]
    mono = [gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace",
            "SFMono-Regular", "Menlo", "monospace"]
    theme = gr.themes.Base(font=font, font_mono=mono).set(
        body_background_fill=PAPER,
        body_text_color=INK,
        body_text_color_subdued=MUTED,
        background_fill_primary="#ffffff",
        background_fill_secondary=PANEL,
        border_color_primary=LINE,
        border_color_accent=INK,
        color_accent=BLUE,
        color_accent_soft="#eceefe",
        link_text_color=BLUE,
        link_text_color_hover=INK,
        block_background_fill="#ffffff",
        block_border_color=LINE,
        block_border_width="1px",
        block_radius="16px",
        block_shadow="none",
        block_padding="16px",
        block_label_background_fill="transparent",
        block_label_border_width="0px",
        block_label_text_color=MUTED,
        block_label_text_size="12px",
        block_label_text_weight="500",
        block_title_text_color=INK,
        block_title_text_size="14px",
        block_title_text_weight="600",
        block_info_text_color=MUTED,
        block_info_text_size="12px",
        panel_background_fill="#ffffff",
        panel_border_color=LINE,
        input_background_fill="#ffffff",
        input_background_fill_focus="#ffffff",
        input_border_color=LINE,
        input_border_color_focus=INK,
        input_radius="13px",
        input_shadow="none",
        input_shadow_focus="0 0 0 3px rgba(68, 93, 225, .18)",
        button_large_radius="999px",
        button_medium_radius="999px",
        button_small_radius="999px",
        button_large_padding="14px 28px",
        button_large_text_size="15px",
        button_large_text_weight="600",
        button_small_text_size="13px",
        button_small_text_weight="500",
        button_primary_background_fill=INK,
        button_primary_background_fill_hover="#2b2b2b",
        button_primary_border_color=INK,
        button_primary_border_color_hover="#2b2b2b",
        button_primary_text_color="#ffffff",
        button_primary_text_color_hover="#ffffff",
        button_primary_shadow="none",
        button_secondary_background_fill="#ffffff",
        button_secondary_background_fill_hover=PANEL,
        button_secondary_border_color=LINE,
        button_secondary_border_color_hover=INK,
        button_secondary_text_color=INK,
        button_secondary_shadow="none",
        checkbox_label_background_fill="#ffffff",
        checkbox_label_background_fill_hover=PANEL,
        checkbox_label_background_fill_selected=INK,
        checkbox_label_border_color=LINE,
        checkbox_label_border_color_hover=INK,
        checkbox_label_border_color_selected=INK,
        checkbox_label_border_width="1px",
        checkbox_label_text_color=INK,
        checkbox_label_text_color_selected="#ffffff",
        checkbox_label_text_size="14px",
        checkbox_label_text_weight="500",
        checkbox_label_padding="9px 16px",
        checkbox_label_gap="8px",
        checkbox_background_color="#ffffff",
        checkbox_background_color_selected=LIME,
        checkbox_border_color=LINE,
        checkbox_border_color_selected=LIME,
        checkbox_border_radius="6px",
        checkbox_shadow="none",
        loader_color=BLUE,
        slider_color=BLUE,
        table_border_color=LINE,
        table_even_background_fill="#ffffff",
        table_odd_background_fill="#fbfaf7",
        table_radius="16px",
        table_text_color=INK,
        accordion_text_color=INK,
        error_background_fill="#fff4ef",
        error_border_color=ORANGE,
        error_text_color=INK,
    )
    # The design is light-only: make every *_dark variable resolve to its
    # light value so a browser in dark mode renders the same page.
    for key in list(vars(theme)):
        if key.endswith("_dark") and hasattr(theme, key[:-5]):
            setattr(theme, key, getattr(theme, key[:-5]))
    return theme


# Gradio follows the OS colour scheme by toggling a `dark` class; keep it off.
FORCE_LIGHT_JS = """
() => {
  const strip = () => document.querySelectorAll('.dark').forEach(
      el => el.classList.remove('dark'));
  strip();
  new MutationObserver(strip).observe(document.documentElement,
      {attributes: true, subtree: true, attributeFilter: ['class']});
}
"""


CSS = f"""
:root {{
  --ink: {INK}; --muted: {MUTED}; --paper: {PAPER}; --panel: {PANEL};
  --line: {LINE}; --blue: {BLUE}; --orange: {ORANGE}; --lime: {LIME};
  --lavender: {LAVENDER}; --night: {NIGHT};
}}
/* Gradio prefixes rules inside @media with the container class, so the
   container's own gutters are fluid here instead of media-query driven. */
.gradio-container {{ max-width: 1180px !important; margin: 0 auto !important;
  padding: 0 clamp(14px, 4.5vw, 56px) 64px !important; }}
.gradio-container main.app {{ padding-left: 0 !important; padding-right: 0 !important; }}
.gradio-container, .gradio-container * {{ -webkit-font-smoothing: antialiased; }}
footer {{ display: none !important; }}
.html-container.padding {{ padding: 0 !important; }}
.block:has(> .html-container) {{ overflow: visible !important; }}

/* 1 · top bar */
.topbar {{ display: flex; align-items: center; justify-content: space-between;
  gap: 24px; padding: 18px 0; border-bottom: 1px solid var(--line); }}
.brand {{ display: flex; align-items: center; gap: 12px; text-decoration: none;
  color: var(--ink) !important; }}
.brand-mark {{ width: 34px; height: 34px; border-radius: 9px; background: var(--ink);
  display: grid; place-items: center; }}
.brand-name {{ font-size: 15px; font-weight: 650; line-height: 1.1; }}
.brand-sub {{ font-size: 11px; color: var(--muted); letter-spacing: .02em; }}
.topnav {{ display: flex; gap: 28px; }}
.topnav a {{ color: var(--ink) !important; text-decoration: none; font-size: 14px; }}
.topnav a:hover {{ color: var(--blue) !important; }}
.topnav a span {{ color: var(--muted); font-variant-numeric: tabular-nums;
  margin-right: 6px; font-size: 12px; }}
.pill-link {{ background: var(--ink); color: #fff !important; text-decoration: none;
  border-radius: 999px; padding: 10px 18px; font-size: 14px; white-space: nowrap; }}
.pill-link:hover {{ background: #2b2b2b; }}

/* 2 · hero */
.hero {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 56px;
  align-items: end; padding: 72px 0 56px; }}
.eyebrow {{ font-size: 13px; font-weight: 650; letter-spacing: .08em;
  text-transform: uppercase; color: var(--muted); margin: 0 0 18px; }}
.hero h1 {{ font-size: clamp(40px, 5.2vw, 60px); line-height: 1.0;
  font-weight: 560; letter-spacing: -.035em; margin: 0; color: var(--ink); }}
.accent {{ color: var(--blue); text-decoration: underline;
  text-decoration-color: var(--orange); text-decoration-thickness: .075em;
  text-underline-offset: .12em; }}
.hero-lede {{ font-size: 19px; line-height: 1.45; margin: 0 0 28px;
  color: var(--ink); }}
.stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0; }}
.stat {{ border-top: 1px solid var(--line); padding: 14px 14px 0 0; }}
.stat b {{ display: block; font-size: 30px; font-weight: 560; letter-spacing: -.02em;
  font-variant-numeric: tabular-nums; }}
.stat span {{ font-size: 13px; color: var(--muted); }}

/* 3 · step panels */
.step {{ background: var(--panel) !important; border-radius: 28px !important;
  padding: 36px 40px 40px !important; margin-top: 20px !important;
  gap: 18px !important; border: 0 !important; scroll-margin-top: 24px; }}
.step-head {{ display: grid; grid-template-columns: 1.1fr 1fr; gap: 40px;
  align-items: end; margin-bottom: 6px; }}
.step-tag {{ display: flex; align-items: center; gap: 12px; margin-bottom: 14px; }}
.step-num {{ width: 30px; height: 30px; border-radius: 999px; background: #fff;
  border: 1px solid var(--line); display: grid; place-items: center;
  font-size: 12px; font-weight: 650; font-variant-numeric: tabular-nums; }}
.step-tag .eyebrow {{ margin: 0; font-size: 12px; }}
.step-head h2 {{ font-size: clamp(28px, 3.2vw, 40px); line-height: 1.04;
  letter-spacing: -.03em; font-weight: 560; margin: 0; color: var(--ink); }}
.step-head p {{ font-size: 15px; line-height: 1.5; color: var(--muted); margin: 0; }}
.subhead {{ display: flex; align-items: baseline; justify-content: space-between;
  gap: 16px; margin: 14px 0 0; }}
.subhead h3 {{ font-size: 20px; font-weight: 600; letter-spacing: -.01em; margin: 0; }}
.subhead span {{ font-size: 13px; color: var(--muted); }}
.chip-row {{ gap: 8px !important; }}
.chip-row button {{ flex: 0 0 auto !important; min-width: 0 !important; }}

/* checkbox chips: hide the box, the pill itself carries the state */
.chips label {{ border-radius: 999px !important; transition: background .15s, color .15s; }}
.chips label input[type=checkbox] {{ display: none !important; }}
.chips .wrap {{ gap: 8px !important; }}
.segmented .wrap {{ background: var(--panel); border-radius: 999px;
  padding: 4px; gap: 4px !important; display: inline-flex !important; }}
.segmented label {{ border: 0 !important; border-radius: 999px !important;
  background: transparent !important; color: var(--ink) !important; }}
.segmented label.selected {{ background: #fff !important;
  box-shadow: 0 2px 10px rgba(0,0,0,.08); font-weight: 600 !important; }}
.segmented label:not(.selected) {{ color: var(--muted) !important; }}
.segmented label input {{ display: none !important; }}

/* primary actions */
.cta {{ align-items: center !important; gap: 16px !important; margin-top: 4px; }}
.cta button.primary {{ flex: 0 0 auto !important; min-width: 240px !important; }}

/* status notes */
.note {{ display: flex; gap: 10px; align-items: flex-start; font-size: 14px;
  line-height: 1.45; padding: 12px 16px; border-radius: 14px; background: #fff;
  border: 1px solid var(--line); }}
.note .dot {{ width: 8px; height: 8px; border-radius: 99px; margin-top: 6px;
  flex: 0 0 auto; background: var(--muted); }}
.note-ok .dot {{ background: #4caf50; }}
.note-warn {{ border-color: rgba(240,111,60,.45); background: #fff8f4; }}
.note-warn .dot {{ background: var(--orange); }}
.note-info .dot {{ background: var(--blue); }}
.note b {{ font-weight: 650; }}
.note code, .mono {{ font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
  font-size: 12px; }}

/* plan bar */
.plan {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px 22px;
  background: var(--ink); color: #fff; border-radius: 16px; padding: 14px 20px;
  font-size: 14px; }}
.plan span, .plan b {{ color: #fff !important; }}
.plan .eyebrow {{ color: rgba(255,255,255,.6) !important; margin: 0; font-size: 11px; }}
.plan b {{ font-size: 18px; font-weight: 600; font-variant-numeric: tabular-nums; }}
.plan .x {{ color: rgba(255,255,255,.4) !important; }}
.plan .total b {{ color: var(--lime) !important; }}
.plan .narrow {{ flex-basis: 100%; color: rgba(255,255,255,.65) !important; font-size: 12px; }}
.plan.over {{ background: #3a1a0e; }}

/* 4 · cards */
.wm-card {{ border-radius: 16px !important; border: 1px solid var(--line) !important;
  background: #fff !important; padding: 18px 20px !important; gap: 14px !important; }}
.wm-card > .styler, .wm-card .styler {{ background: transparent !important; }}
.card-head {{ display: flex; align-items: center; justify-content: space-between;
  gap: 12px; }}
.card-head h4 {{ margin: 0; font-size: 22px; font-weight: 560; letter-spacing: -.02em; }}
.tag {{ font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
  border-radius: 999px; padding: 5px 10px; border: 1px solid var(--line);
  color: var(--muted); background: #fff; }}
.tag-ai {{ background: #eceefe; color: var(--blue); border-color: transparent; }}
.tag-trad {{ background: #f3f2ec; color: #5b5a54; border-color: transparent; }}
.tag-fail {{ background: #fff1ea; color: #b5441b; border-color: transparent; }}
.payload {{ font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace;
  font-size: 12px; color: var(--muted); word-break: break-all; margin-top: 10px; }}
.payload b {{ color: var(--ink); font-weight: 500; }}

/* 5 · metric strips */
.metrics {{ display: grid; grid-auto-flow: column; grid-auto-columns: 1fr;
  border-top: 1px solid var(--line); margin-top: 14px; }}
.metric {{ padding: 10px 12px 0 0; }}
.metric + .metric {{ border-left: 1px solid var(--line); padding-left: 12px; }}
.metric small {{ display: block; font-size: 10px; letter-spacing: .08em;
  text-transform: uppercase; color: var(--muted); margin-bottom: 4px; }}
.metric b {{ font-size: 16px; font-weight: 600; font-variant-numeric: tabular-nums; }}
.metric b.good {{ color: #3d7a00; }}
.metric b.bad {{ color: #c2410c; }}

/* results summary */
.summary {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 12px; }}
.sum-card {{ background: #fff; border: 1px solid var(--line); border-radius: 16px;
  padding: 16px 18px; }}
.sum-card .top {{ display: flex; flex-direction: column; align-items: flex-start;
  gap: 6px; }}
.sum-card h5 {{ margin: 0; font-size: 16px; font-weight: 600; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; }}
.sum-card .big {{ font-size: 30px; font-weight: 560; letter-spacing: -.02em;
  margin: 12px 0 2px; font-variant-numeric: tabular-nums; }}
.sum-card .big span {{ font-size: 15px; color: var(--muted); font-weight: 500; }}
.sum-card .lbl {{ font-size: 12px; color: var(--muted); }}
.bar {{ height: 6px; border-radius: 99px; background: #eeede8; margin: 12px 0 10px;
  overflow: hidden; display: flex; }}
.bar i {{ display: block; height: 100%; }}
.bar .s {{ background: var(--ink); }}
.bar .r {{ background: var(--orange); }}
.bar .d {{ background: #d9d6cc; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 6px 16px; font-size: 12px;
  color: var(--muted); margin-top: 14px; }}
.legend i {{ display: inline-block; width: 9px; height: 9px; border-radius: 3px;
  margin-right: 6px; vertical-align: -1px; }}

/* results table: text columns in the UI face, bit strings stay mono */
.results-table table {{ font-variant-numeric: tabular-nums; }}
.results-table tbody td, .results-table tbody td span {{
  font-family: 'Inter', ui-sans-serif, -apple-system, sans-serif !important;
  font-size: 13px !important; }}
.results-table tbody td:last-child, .results-table tbody td:last-child span {{
  font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace !important;
  font-size: 12px !important; word-break: break-all; }}
.results-table thead th {{ background: #fff !important; font-size: 11px !important;
  text-transform: uppercase; letter-spacing: .06em; color: var(--muted) !important; }}

/* three-up comparison: clean / watermarked / attacked */
.compare {{ gap: 0 !important; border-radius: 20px !important; overflow: hidden;
  border: 1px solid var(--line) !important; background: #fff;
  align-items: stretch !important; }}
.compare > .cmp {{ justify-content: flex-start !important; }}
.cmp {{ padding: 22px 20px 20px !important; gap: 12px !important; min-width: 0 !important; }}
.cmp-clean {{ background: var(--lavender) !important; }}
.cmp-wm {{ background: #fff !important; border-left: 1px solid var(--line) !important; }}
.cmp-dist {{ background: var(--night) !important; }}
.cmp .metrics {{ grid-auto-flow: row; grid-template-columns: 1fr 1fr; row-gap: 10px; }}
.cmp .metric:nth-child(odd) {{ border-left: 0; padding-left: 0; }}
.cmp-dist, .cmp-dist h4, .cmp-dist .metric b {{ color: #fff !important; }}
.cmp-dist .metric small, .cmp-dist .cmp-sub {{ color: rgba(255,255,255,.6) !important; }}
.cmp-dist .metrics, .cmp-dist .metric + .metric {{ border-color: rgba(255,255,255,.16) !important; }}
.cmp-dist .metric b.good {{ color: var(--lime) !important; }}
.cmp-dist .metric b.bad {{ color: #ff9b73 !important; }}
.cmp-dist .payload {{ color: rgba(255,255,255,.55); }}
.cmp-dist .payload b {{ color: #fff; }}
.cmp .block {{ border-radius: 14px !important; }}
.cmp-sub {{ font-size: 13px; color: var(--muted); margin-top: 4px; min-height: 18px; }}
.cmp-head h4 {{ margin: 0; font-size: 22px; font-weight: 560; letter-spacing: -.02em; }}
.spec img {{ border-radius: 12px; }}
.spec.block {{ padding: 0 !important; border: 0 !important; background: transparent !important; }}

.foot {{ display: flex; flex-direction: column; gap: 4px; font-size: 12px;
  line-height: 1.6; color: var(--muted); border-top: 1px solid var(--line);
  margin: 12px 4px 0; padding: 18px 0 8px; }}

@media (max-width: 900px) {{
  .hero, .step-head {{ grid-template-columns: 1fr; gap: 24px; }}
  .topnav {{ display: none; }}
  .step {{ padding: 26px 20px 28px !important; }}
  .cmp-wm {{ border-left: 0 !important; }}
}}
@media (max-width: 600px) {{
  .pill-link {{ display: none; }}
  .hero {{ padding: 40px 0 32px; }}
  .hero h1 {{ font-size: 38px; }}
  .segmented .wrap {{ border-radius: 20px; }}
  .step {{ padding: 22px 14px 24px !important; border-radius: 22px !important; }}
}}
"""


# ─── HTML builders ────────────────────────────────────────────────────────────

def esc(x) -> str:
    return html.escape(str(x), quote=True)


_WAVE_SVG = (
    '<svg width="18" height="14" viewBox="0 0 18 14" fill="none" aria-hidden="true">'
    '<path d="M1 7h2M5 3v8M9 1v12M13 4v6M17 7h0" stroke="#fff" stroke-width="2" '
    'stroke-linecap="round"/></svg>')


def topbar() -> str:
    nav = "".join(
        f'<a href="#{anchor}"><span>{num}</span>{label}</a>'
        for num, label, anchor in (("01", "Input", "step-input"),
                                   ("02", "Watermark", "step-watermark"),
                                   ("03", "Attack", "step-attack"),
                                   ("04", "Results", "step-results")))
    return (
        '<header class="topbar">'
        f'<a class="brand" href="#top"><span class="brand-mark">{_WAVE_SVG}</span>'
        '<span><div class="brand-name">Audio Watermark Robustness</div>'
        '<div class="brand-sub">SoK artifact · interactive demo</div></span></a>'
        f'<nav class="topnav" aria-label="Demo steps">{nav}</nav>'
        '<a class="pill-link" href="#step-input">Start with your audio ↓</a>'
        '</header>')


def hero(n_methods: int, n_types: int, n_settings: int) -> str:
    return (
        '<section class="hero" id="top"><div>'
        '<p class="eyebrow">SoK: Is Audio Watermarking Robust to Removal Attacks?</p>'
        '<h1>Embed a watermark.<br><span class="accent">Attack it.</span><br>'
        'See what survives.</h1></div>'
        '<div><p class="hero-lede">Run the benchmark\'s watermarking methods and '
        'digital-level removal attacks on your own audio, then compare bit '
        'recovery and perceptual quality side by side.</p>'
        '<div class="stats">'
        f'<div class="stat"><b>{n_methods}</b><span>watermark methods</span></div>'
        f'<div class="stat"><b>{n_types}</b><span>digital attack types</span></div>'
        f'<div class="stat"><b>{n_settings}</b><span>attack settings</span></div>'
        '</div></div></section>')


def step_head(num: str, eyebrow: str, title: str, lede: str) -> str:
    return (
        '<div class="step-head"><div>'
        f'<div class="step-tag"><span class="step-num">{num}</span>'
        f'<p class="eyebrow">{eyebrow}</p></div>'
        f'<h2>{title}</h2></div>'
        f'<p>{lede}</p></div>')


def subhead(title: str, aside: str = "") -> str:
    return (f'<div class="subhead"><h3>{title}</h3>'
            f'<span>{aside}</span></div>')


def note(kind: str, text: str) -> str:
    """kind: ok | warn | info.  `text` may contain trusted inline HTML."""
    if not text:
        return ""
    return (f'<div class="note note-{kind}"><span class="dot"></span>'
            f'<div>{text}</div></div>')


def kind_tag(kind: str) -> str:
    cls = "tag-ai" if kind.lower().startswith("ai") else "tag-trad"
    return f'<span class="tag {cls}">{esc(kind)}</span>'


def metric_strip(items) -> str:
    """items: iterable of (label, value, tone) with tone in {'', 'good', 'bad'}."""
    cells = "".join(
        f'<div class="metric"><small>{esc(label)}</small>'
        f'<b class="{tone}">{esc(value)}</b></div>'
        for label, value, tone in items)
    return f'<div class="metrics">{cells}</div>'


def acc_tone(acc) -> str:
    if acc is None or acc != acc:
        return ""
    return "good" if acc >= SURVIVE_ACC else "bad"


def payload_line(label: str, bits: str, limit: int = 128) -> str:
    shown = bits if len(bits) <= limit else bits[:limit] + "…"
    return (f'<div class="payload">{esc(label)} <b>{esc(shown)}</b>'
            + (f' ({len(bits)} bits)' if len(bits) > limit else '') + '</div>')


def method_card(name: str, kind: str, body: str) -> str:
    return (f'<div class="card-head"><h4>{esc(name)}</h4>{kind_tag(kind)}</div>'
            f'{body}')


def plan_bar(n_types: int, n_settings: int, n_methods: int, n_jobs: int,
             cap: int, narrowed: str = "") -> str:
    over = n_jobs > cap
    extra = (f'<span class="narrow">Narrowed: {esc(narrowed)}</span>'
             if narrowed else "")
    if over:
        extra += (f'<span class="narrow">Above the cap of {cap} evaluations: '
                  'deselect some methods, attack types or settings '
                  '(or raise SOK_DEMO_MAX_JOBS).</span>')
    return (
        f'<div class="plan{" over" if over else ""}"><p class="eyebrow">Plan</p>'
        f'<span><b>{n_types}</b> attack type{"s" if n_types != 1 else ""}</span>'
        f'<span class="x">·</span><span><b>{n_settings}</b> settings</span>'
        f'<span class="x">×</span><span><b>{n_methods}</b> method'
        f'{"s" if n_methods != 1 else ""}</span>'
        f'<span class="x">=</span><span class="total"><b>{n_jobs}</b> evaluations</span>'
        f'{extra}</div>')


def summary_cards(stats) -> str:
    """stats: list of dicts with name, kind, n, survived, removed_q, removed_d,
    mean_acc."""
    if not stats:
        return ""
    cards = []
    for s in stats:
        n = max(s["n"], 1)
        pct = lambda k: f'{100.0 * s[k] / n:.1f}%'  # noqa: E731
        cards.append(
            '<div class="sum-card"><div class="top">'
            f'<h5>{esc(s["name"])}</h5>{kind_tag(s["kind"])}</div>'
            f'<div class="big">{s["survived"]}<span> / {s["n"]} survived</span></div>'
            f'<div class="lbl">mean bit recovery {s["mean_acc"]:.3f}</div>'
            f'<div class="bar"><i class="s" style="width:{pct("survived")}"></i>'
            f'<i class="r" style="width:{pct("removed_q")}"></i>'
            f'<i class="d" style="width:{pct("removed_d")}"></i></div>'
            f'<div class="lbl">{s["removed_q"]} quality-preserving removal'
            f'{"s" if s["removed_q"] != 1 else ""}</div></div>')
    legend = (
        '<div class="legend">'
        f'<span><i style="background:{INK}"></i>survived '
        f'(bit recovery ≥ {SURVIVE_ACC:.2f})</span>'
        f'<span><i style="background:{ORANGE}"></i>removed, ViSQOL ≥ '
        f'{QUALITY_VISQOL:.0f}</span>'
        '<span><i style="background:#d9d6cc"></i>removed, audio degraded '
        'or ViSQOL n/a</span></div>')
    return f'<div class="summary">{"".join(cards)}</div>{legend}'


def compare_head(title: str, sub: str) -> str:
    return (f'<div class="cmp-head"><h4>{esc(title)}</h4>'
            f'<div class="cmp-sub">{esc(sub)}</div></div>')


def footer() -> str:
    return (
        '<div class="foot"><span>Bit recovery: fraction of payload bits '
        'recovered (a decode refusal counts as 0). SI-SNR and ViSQOL v3 are '
        'computed against the uploaded original.</span>'
        '<span>Same distortion and metric code as the paper benchmark '
        '(<span class="mono">scripts/benchmark_utils.py</span>).</span></div>')
