"""
Two-Stage Parallel Full-Text Audit Workflow (run_workflow script)
================================================================
Stage 1 (Extract):
  Fans out across all extracted PDF texts in search_pipeline/fulltext_audit/texts/{UID}.txt
  that do not yet have raw/{UID}.json. Uses resilient waves of parallel read-only agents
  with strict JSON schema enforcement and mandatory verbatim quotes + page numbers.
  Saves every paper immediately to raw/{UID}.json (100% incremental / resumable).

Stage 2 (Verify — Automated Cross-Check replacing manual spot-checking):
  1. Runs deterministic Python quote-grounding + rule-based red-flag checks on every paper.
  2. Fans out independent Verifier Agents (batches of 4 papers) to audit ALL papers against
     their verbatim quotes and raw text files, resolving every red flag and preventing
     Related-Work leaks, objective-vs-subjective MOS confusion, simulated-vs-real physical
     re-recording confusion, or downstream-ASV-EER confusion.
  3. Saves final audited JSONs to verified/{UID}.json.

Args (optional JSON object):
  - stage: "extract" | "verify" | "all" (default: "all")
  - wave_size: int (default: 15)
  - limit: int (default: 0 = all pending papers; set >0 for pilot run)
  - uids: list[str] (optional explicit subset of UIDs)
  - model: str (default: "flash")
"""

import json
import os
import re

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
AUDIT_DIR = os.path.join(BASE_DIR, "fulltext_audit")
TEXT_DIR = os.path.join(AUDIT_DIR, "texts")
RAW_DIR = os.path.join(AUDIT_DIR, "raw")
VER_DIR = os.path.join(AUDIT_DIR, "verified")
INDEX_PATH = os.path.join(AUDIT_DIR, "extraction_index.json")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(VER_DIR, exist_ok=True)

stage = (args or {}).get("stage", "all")
wave_size = int((args or {}).get("wave_size", 15))
limit = int((args or {}).get("limit", 0))
explicit_uids = (args or {}).get("uids") or []
model_tier = (args or {}).get("model", "flash")

PAPER_SCHEMA = {
    "type": "object",
    "required": [
        "uid",
        "paradigm",
        "target_modality",
        "dim1_domain",
        "dim1_transforms",
        "dim1_multi_transform",
        "dim1_evidence",
        "dim2_payload_ecc",
        "dim2_payload_scrambling",
        "dim2_cryptographic_key",
        "dim2_temporal_granularity",
        "dim2_sync_mechanism",
        "dim2_evidence",
        "dim3_band_coverage",
        "dim3_band_selection",
        "dim3_freq_range_reported",
        "dim3_psychoacoustic_masking",
        "dim3_evidence",
        "dim4_embedder_type",
        "dim4_uses_inn",
        "dim4_distortion_layer",
        "dim4_distortion_layer_count",
        "dim4_evidence",
        "dim5_eval_imperceptibility_metrics",
        "dim5_subjective_listening_test",
        "dim5_eval_robustness_metrics",
        "dim5_fpr_calibrated_eval",
        "dim5_eval_attacks_digital_dsp",
        "dim5_eval_attacks_desync",
        "dim5_eval_attacks_ai_neural",
        "dim5_eval_attacks_physical_real",
        "dim5_eval_attacks_simulated_rir",
        "dim5_eval_composite_attacks",
        "dim5_open_source_code",
        "dim5_code_url",
        "dim5_evidence_eval",
    ],
    "properties": {
        "uid": {"type": "string"},
        "paradigm": {"type": "string", "enum": ["Traditional", "Post-hoc AI", "In-generation AI"]},
        "target_modality": {"type": "string", "enum": ["Speech", "Music", "General Audio"]},
        "dim1_domain": {
            "type": "string",
            "enum": ["Time/Waveform", "Transform", "Generative Latent/Codec/Token"],
        },
        "dim1_transforms": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": [
                    "STFT/Spectrogram",
                    "DWT/LWT/DWPT/SWT",
                    "DCT/MDCT/IntDCT",
                    "FFT/DFT",
                    "SVD/QR/Schur/Matrix",
                    "EMD/IMF",
                    "Cepstrum/MFCC/LPC",
                    "Time/Waveform/Echo",
                    "Generative Latent/Codec/Token",
                    "Other",
                ],
            },
        },
        "dim1_multi_transform": {"type": "boolean"},
        "dim1_evidence": {"type": "string"},
        "dim2_payload_ecc": {"type": "boolean"},
        "dim2_payload_scrambling": {"type": "boolean"},
        "dim2_cryptographic_key": {"type": "boolean"},
        "dim2_temporal_granularity": {
            "type": "string",
            "enum": ["None", "Block-level", "Frame-level", "Sample-level", "Unclear"],
        },
        "dim2_sync_mechanism": {
            "type": "string",
            "enum": [
                "None",
                "Sync code / Header",
                "Invariant feature / Peak / Energy",
                "Implicit neural / Localization",
                "Sliding window / Brute-force / DTW",
            ],
        },
        "dim2_evidence": {"type": "string"},
        "dim3_band_coverage": {
            "type": "string",
            "enum": ["Band-limited", "Full-band", "N/A (Latent/Token)", "Unclear"],
        },
        "dim3_band_selection": {
            "type": "string",
            "enum": ["Handcrafted", "Learned", "Hybrid", "N/A (Latent/Token)", "Unclear"],
        },
        "dim3_freq_range_reported": {"type": "string"},
        "dim3_psychoacoustic_masking": {"type": "boolean"},
        "dim3_evidence": {"type": "string"},
        "dim4_embedder_type": {
            "type": "string",
            "enum": [
                "Handcrafted coeff./phase mod.",
                "Trained neural encoder / INN",
                "Per-sample adversarial optim.",
                "Generative latent / token bias",
            ],
        },
        "dim4_uses_inn": {"type": "boolean"},
        "dim4_distortion_layer": {"type": "boolean"},
        "dim4_distortion_layer_count": {"type": "integer"},
        "dim4_evidence": {"type": "string"},
        "dim5_eval_imperceptibility_metrics": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": [
                    "SNR/PSNR/SegSNR/SDR",
                    "PESQ",
                    "ODG/PEAQ",
                    "ViSQOL",
                    "STOI",
                    "UTMOS/DNSMOS/NISQA",
                    "LSD/MCD/FAD/Mel-dist",
                    "Subjective (MOS/MUSHRA/ABX/SDG)",
                    "Other",
                ],
            },
        },
        "dim5_subjective_listening_test": {"type": "boolean"},
        "dim5_eval_robustness_metrics": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": [
                    "BER / Bit Accuracy",
                    "NC / NCC / Correlation",
                    "FPR / TPR / FNR / ROC / AUC / EER (watermark)",
                    "Detection Accuracy / F1 / Precision / Recall",
                    "Other",
                ],
            },
        },
        "dim5_fpr_calibrated_eval": {"type": "boolean"},
        "dim5_eval_attacks_digital_dsp": {"type": "boolean"},
        "dim5_eval_attacks_desync": {"type": "boolean"},
        "dim5_eval_attacks_ai_neural": {"type": "boolean"},
        "dim5_eval_attacks_physical_real": {"type": "boolean"},
        "dim5_eval_attacks_simulated_rir": {"type": "boolean"},
        "dim5_eval_composite_attacks": {"type": "boolean"},
        "dim5_open_source_code": {"type": "boolean"},
        "dim5_code_url": {"type": "string"},
        "dim5_evidence_eval": {"type": "string"},
    },
}

VERIFY_BATCH_SCHEMA = {
    "type": "object",
    "required": ["results"],
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["uid", "verified_record", "corrections"],
                "properties": {
                    "uid": {"type": "string"},
                    "verified_record": PAPER_SCHEMA,
                    "corrections": {"type": "array", "items": {"type": "string"}},
                },
            },
        }
    },
}

EXTRACT_INSTRUCTIONS = """You are a rigorous security researcher performing a full-text SoK audit of ONE audio watermarking paper.
Extract the architectural design and empirical evaluation of ONLY the paper's OWN PROPOSED METHOD (NEVER copy components, attacks, or metrics mentioned only in Related Work, Background, or Baseline descriptions!).

Strict coding rules:
1. paradigm:
   - "Traditional": analytical DSP / handcrafted coefficient, phase, echo, QIM, spread-spectrum, patchwork, or matrix-decomposition embedding (even if using genetic/PSO/fuzzy optimization for scaling factors).
   - "Post-hoc AI": neural encoder-decoder, INN, CNN/Transformer/Mamba, LightGBM/RF, or per-sample adversarial optimization applied AFTER audio already exists.
   - "In-generation AI": embeds directly inside a generative audio/speech model, neural vocoder, diffusion latent, neural audio codec quantizer/RVQ, or discrete audio token sampler (or model weights for generative attribution).
2. dim1_multi_transform: true ONLY if the proposed embedder cascades >= 2 distinct analytical transforms (e.g., DWT+DCT, DWT+SVD, DCT+SVD, LWT+Schur, FFT+SVD). Single-transform STFT or DWT alone is false.
3. dim2_payload_ecc / dim2_payload_scrambling / dim2_cryptographic_key:
   - ecc: BCH, Reed-Solomon, LDPC, Hamming, convolutional, turbo, polar, or explicit repetition/majority error-correction coding.
   - scrambling: Arnold transform, chaotic map (logistic/tent/Baker/Henon/Lorenz), or explicit bit/image permutation.
   - cryptographic_key: secret/private/public/asymmetric key, PRNG seed key, keyed hash/signature, AES/DES/NTRU/cryptographic key used to embed or verify.
4. dim2_temporal_granularity:
   - "None": payload embedded once over the clip or sequentially across segments without temporal repetition of the payload.
   - "Block-level": payload repeated across fixed-length blocks/segments (e.g., 1s blocks, sync-code delimited repeating packets/blocks).
   - "Frame-level": every STFT/codec/speech frame carries the payload or frame-wise localization message (e.g., Timbre, TraceableSpeech).
   - "Sample-level": per-sample temporal localization/masking (e.g., AudioSeal).
5. dim3_band_coverage & dim3_band_selection:
   - If dim1_domain == "Generative Latent/Codec/Token" and no frequency-axis sub-band selection is performed, set BOTH to "N/A (Latent/Token)".
   - "Band-limited": explicitly restricts embedding to a sub-band (e.g., DWT approximation cA/low-freq, mid-freq DCT, 1-4 kHz, 3-7 kHz, selected subbands).
   - "Full-band": modifies across the full spectrum / entire STFT / raw waveform without restricting to a sub-band.
   - "Hybrid" selection: neural embedder combined with explicit handcrafted sub-band bounds or analytical psychoacoustic masking (e.g., SilentCipher).
6. dim4_distortion_layer:
   - true ONLY if a differentiable/simulated attack/noise/distortion layer is inserted DURING TRAINING of a neural/ML embedder.
   - ALWAYS false for purely analytical Traditional methods (no neural training) and ALWAYS false if attacks are only applied at TEST TIME!
   - dim4_distortion_layer_count: integer count of distinct attack/distortion types inside the training distortion layer (0 if false; -1 if true but exact count is unspecified).
7. dim5_subjective_listening_test:
   - true ONLY if the authors actually ran a HUMAN listening test (MOS with human listeners, MUSHRA, ABX, SDG with human subjects) in THEIR OWN experiments!
   - NEVER true for objective metrics like PESQ, MOS-LQO, POLQA, PEAQ/ODG, ViSQOL, UTMOS, DNSMOS, NISQA, or mentioning that prior work did listening tests!
8. dim5_fpr_calibrated_eval:
   - true ONLY if the authors evaluate WATERMARK detection false-positive rate (FPR, FAR, false-alarm rate, ROC/AUC, EER of watermark detection, Neyman-Pearson threshold, or p-value calibration) in THEIR OWN experiments!
   - NEVER true for downstream speaker-verification (ASV) EER or steganalysis EER!
9. dim5_eval_attacks_physical_real vs dim5_eval_attacks_simulated_rir:
   - physical_real = true ONLY if the authors actually played watermarked audio through real physical loudspeakers and re-recorded it via a real microphone (over-the-air / acoustic recapturing / real room playback).
   - simulated_rir = true if they simulated room impulse responses (RIR), reverberation, or simulated DA/AD/acoustic channels in software. (Both can be true if they did both!)
10. dim5_eval_composite_attacks: true ONLY if the authors evaluate combined / sequential / compound attacks (two or more distortions applied together or in sequence, e.g., MP3 + noise, cropping + resampling) in THEIR OWN experiments.
11. dim5_open_source_code: true ONLY if the paper gives a public URL or explicitly states source code is publicly released (put exact URL in dim5_code_url, else ""). Do NOT count demo-audio-only pages without code unless code is explicitly stated as available there.
12. Every `*_evidence` field MUST quote short verbatim snippet(s) directly from the paper text with page number `(Page X)` so an auditor can verify your coding.

Call the `finish` tool directly with the JSON object matching the schema. Do NOT run shell commands or search the web. Only call `read_file` if the paper text below was truncated in the middle and you need to inspect the omitted middle pages."""


def atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def norm_str(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def compute_red_flags(uid, rec, raw_text):
    """Deterministic Python cross-check & quote-grounding audit for Stage 2."""
    flags = []
    txt_low = raw_text.lower()
    txt_norm = norm_str(raw_text)

    # 1. Logical consistency checks
    if rec.get("paradigm") == "Traditional" and rec.get("dim4_distortion_layer"):
        flags.append("FLAG_TRAD_DISTORTION_LAYER: Traditional method marked dim4_distortion_layer=True; verify if actually neural training or just test-time attacks.")
    if rec.get("dim1_multi_transform") and len(rec.get("dim1_transforms") or []) < 2:
        flags.append("FLAG_MULTI_TRANSFORM_LEN: dim1_multi_transform=True but fewer than 2 transforms listed.")
    if rec.get("dim1_domain") == "Generative Latent/Codec/Token" and rec.get("dim3_band_coverage") not in ("N/A (Latent/Token)", "Full-band", "Band-limited"):
        flags.append("FLAG_LATENT_BAND: Check dim3_band_coverage for Generative Latent/Codec/Token.")
    if rec.get("dim4_distortion_layer") and rec.get("dim4_distortion_layer_count", 0) == 0:
        flags.append("FLAG_DL_COUNT_ZERO: dim4_distortion_layer=True but count=0 (should be >0 or -1).")
    if (not rec.get("dim4_distortion_layer")) and rec.get("dim4_distortion_layer_count", 0) != 0:
        flags.append("FLAG_DL_COUNT_NONZERO: dim4_distortion_layer=False but count!=0.")

    # 2. High-risk confusion checks on evaluation flags
    ev_eval = (rec.get("dim5_evidence_eval") or "").lower()
    if rec.get("dim5_subjective_listening_test"):
        if any(k in ev_eval for k in ("mos-lqo", "utmos", "dnsmos", "nisqa", "pesq")) and not any(
            k in ev_eval for k in ("mushra", "abx", "listener", "subject", "participant", "volunteer", "human", "sdg")
        ):
            flags.append("FLAG_SUBJECTIVE_OBJ_MOS: Marked subjective_listening_test=True but evidence mentions objective MOS/PESQ without clear human subjects.")
    else:
        # Check if raw text strongly mentions MUSHRA / ABX / listening test (missed positive?)
        if re.search(r"\bmushra\b|\babx\b|listening test|subjective test|human listeners", txt_low):
            flags.append("FLAG_POSSIBLE_MISSED_SUBJECTIVE: Raw text mentions MUSHRA/ABX/listening test; verify whether authors actually ran one in their own experiments.")

    if rec.get("dim5_fpr_calibrated_eval"):
        if any(k in ev_eval for k in ("speaker verification", "asv", "steganalysis")):
            flags.append("FLAG_FPR_DOWNSTREAM: Marked fpr_calibrated_eval=True but evidence mentions ASV/speaker verification/steganalysis.")
    else:
        if re.search(r"\bfpr\b|false positive rate|false alarm rate|\broc\b|\bauc\b|\bauroc\b|neyman[- ]pearson", txt_low):
            flags.append("FLAG_POSSIBLE_MISSED_FPR: Raw text mentions FPR/ROC/AUC/false alarm; verify if authors actually evaluated watermark FPR/ROC in their own experiments.")

    if rec.get("dim5_eval_attacks_physical_real"):
        if not any(k in ev_eval for k in ("loudspeaker", "speaker", "microphone", "mic", "over-the-air", "over the air", "recaptur", "re-record", "playback", "smartphone", "room", "acoustic")):
            flags.append("FLAG_PHYSICAL_WEAK_EVIDENCE: Marked physical_real=True; verify real speaker-to-mic recording vs simulated RIR.")

    # 3. Open-source URL cross-check
    has_repo_in_text = bool(re.search(r"github\.com/[a-z0-9_.-]+/[a-z0-9_.-]+|gitlab\.com/|huggingface\.co/", txt_low))
    if has_repo_in_text and not rec.get("dim5_open_source_code"):
        flags.append("FLAG_POSSIBLE_MISSED_CODE: Raw text contains a GitHub/GitLab/HF repo URL; verify if it is the authors' own code or only a baseline/dataset.")
    if rec.get("dim5_open_source_code") and not (rec.get("dim5_code_url") or "").strip():
        flags.append("FLAG_CODE_NO_URL: Marked open_source_code=True but dim5_code_url is empty.")

    # 4. Quote grounding check (at least one 4-word contiguous phrase from dim1/dim4/dim5 evidence appears in raw text)
    for ef in ("dim1_evidence", "dim4_evidence", "dim5_evidence_eval"):
        ev = norm_str(rec.get(ef) or "")
        words = ev.split()
        if len(words) >= 5:
            found = False
            for i in range(0, len(words) - 3):
                phrase = " ".join(words[i:i + 4])
                if phrase in txt_norm:
                    found = True
                    break
            if not found:
                flags.append(f"FLAG_QUOTE_GROUNDING_{ef}: No 4-word verbatim match found in PDF text for {ef}; inspect raw file directly.")

    return flags


with open(INDEX_PATH, encoding="utf-8") as f:
    ext_index = json.load(f)

all_uids = sorted(explicit_uids) if explicit_uids else sorted(ext_index.keys())
log(f"Full-text audit workflow started | stage={stage} | total_index={len(ext_index)} | target_uids={len(all_uids)} | wave_size={wave_size} | model={model_tier}")


# ============================================================
# STAGE 1: PARALLEL FULL-TEXT EXTRACTION
# ============================================================
if stage in ("extract", "all"):
    phase("Stage 1: Parallel Full-Text Extraction")
    pending = [u for u in all_uids if u in ext_index and not os.path.exists(os.path.join(RAW_DIR, f"{u}.json"))]
    if limit > 0:
        pending = pending[:limit]
    log(f"Stage 1 pending papers: {len(pending)} (already done: {len(all_uids) - len(pending)})")

    async def extract_one(uid):
        txt_path = ext_index[uid]["txt_path"]
        with open(txt_path, encoding="utf-8") as f:
            txt = f.read()

        if len(txt) <= 70000:
            body = txt
            trunc_note = "(Complete paper text after References stripping is provided inline below. You do NOT need to call read_file.)"
        else:
            body = (
                txt[:50000]
                + f"\n\n[... MIDDLE OMITTED ({len(txt)-65000} chars). If needed to verify experiments/attacks/metrics, use read_file on {txt_path} ...]\n\n"
                + txt[-15000:]
            )
            trunc_note = f"(Long paper: start + end shown inline; full file is at {txt_path} if you need to check omitted middle pages.)"

        prompt = (
            f"Audit paper {uid}\n\n"
            f"{EXTRACT_INSTRUCTIONS}\n\n"
            f"{trunc_note}\n\n"
            f"--- BEGIN PAPER {uid} ---\n{body}\n--- END PAPER {uid} ---"
        )

        last_err = None
        for attempt in range(2):
            try:
                res = await agent(
                    prompt,
                    schema=PAPER_SCHEMA,
                    role=f"Extract {uid}",
                    type_name="research",
                    model=model_tier,
                )
                res["uid"] = uid
                atomic_write_json(os.path.join(RAW_DIR, f"{uid}.json"), res)
                return {"uid": uid, "ok": True}
            except Exception as e:
                last_err = str(e)
        return {"uid": uid, "ok": False, "error": last_err}

    ok_cnt = 0
    fail_list = []
    for wi in range(0, len(pending), wave_size):
        wave = pending[wi:wi + wave_size]
        log(f"  [Extract Wave {wi//wave_size + 1}/{(len(pending)+wave_size-1)//wave_size}] Running {len(wave)} papers ({wave[0]}..{wave[-1]})...")
        results = await parallel(wave, extract_one)
        for r in results:
            if r["ok"]:
                ok_cnt += 1
            else:
                fail_list.append(r)
        log(f"  -> Cumulative extracted this run: {ok_cnt}/{len(pending)} (failed: {len(fail_list)})")

    log(f"Stage 1 finished: ok={ok_cnt}, failed={len(fail_list)}")
    if fail_list:
        log("Stage 1 failures:", json.dumps(fail_list[:10]))


# ============================================================
# STAGE 2: AUTOMATED EVIDENCE VERIFICATION & CROSS-CHECK
# ============================================================
if stage in ("verify", "all"):
    phase("Stage 2: Automated Evidence Verification")
    raw_ready = [
        u for u in all_uids
        if os.path.exists(os.path.join(RAW_DIR, f"{u}.json"))
        and not os.path.exists(os.path.join(VER_DIR, f"{u}.json"))
    ]
    if limit > 0:
        raw_ready = raw_ready[:limit]
    log(f"Stage 2 pending verification: {len(raw_ready)}")

    # Compute deterministic red flags first
    flagged_cnt = 0
    work_items = []
    for u in raw_ready:
        with open(os.path.join(RAW_DIR, f"{u}.json"), encoding="utf-8") as f:
            rec = json.load(f)
        txt_path = ext_index[u]["txt_path"]
        with open(txt_path, encoding="utf-8") as f:
            raw_txt = f.read()
        flags = compute_red_flags(u, rec, raw_txt)
        if flags:
            flagged_cnt += 1
        work_items.append({"uid": u, "record": rec, "flags": flags, "txt_path": txt_path})
    log(f"Deterministic Python pre-audit flagged {flagged_cnt}/{len(work_items)} papers for deeper full-text check.")

    # Batch 4 papers per Verifier Agent, run in parallel waves of 12 batches (=48 papers/wave)
    batch_size = 4
    batches = [work_items[i:i + batch_size] for i in range(0, len(work_items), batch_size)]

    async def verify_batch(bidx_batch):
        bidx, items = bidx_batch
        uids_str = ",".join(x["uid"] for x in items)
        blocks = []
        for x in items:
            blocks.append(
                f"### PAPER {x['uid']} (full text file: {x['txt_path']})\n"
                f"AUTO RED FLAGS: {json.dumps(x['flags'], ensure_ascii=False)}\n"
                f"EXTRACTED RECORD:\n{json.dumps(x['record'], indent=2, ensure_ascii=False)}\n"
            )

        prompt = (
            f"Verify batch {bidx+1}: {uids_str}\n\n"
            "You are an independent Stage-2 Auditor verifying full-text SoK coding for accuracy (ZERO false positives, ZERO Related-Work leaks).\n"
            "For EACH paper below:\n"
            "1. Check EVERY field in EXTRACTED RECORD against its `*_evidence` quotes and strict taxonomy definitions.\n"
            "2. Whenever AUTO RED FLAGS is non-empty—OR whenever `dim5_subjective_listening_test`, `dim5_fpr_calibrated_eval`, "
            "`dim5_eval_attacks_physical_real`, `dim5_eval_composite_attacks`, `dim4_distortion_layer`, or `dim5_open_source_code` "
            "looks doubtful or weakly supported—USE `read_file` on the paper's `txt_path` to verify directly from the paper text!\n"
            "3. Enforce these strict rules:\n"
            "   - `dim4_distortion_layer=true` ONLY for neural/ML training-time distortion layers (NEVER Traditional analytical schemes or test-time-only attacks).\n"
            "   - `dim5_subjective_listening_test=true` ONLY for actual human listening experiments (MOS with human listeners, MUSHRA, ABX, SDG) — NEVER objective PESQ/MOS-LQO/UTMOS/DNSMOS/PEAQ.\n"
            "   - `dim5_fpr_calibrated_eval=true` ONLY for watermark detection FPR/FAR/ROC/AUC/EER/p-value — NEVER downstream ASV EER or steganalysis EER.\n"
            "   - `dim5_eval_attacks_physical_real=true` ONLY for real physical loudspeaker-to-microphone re-recording (NOT purely software-simulated RIR).\n"
            "   - `dim5_open_source_code=true` ONLY if the authors release THEIR OWN code (NOT a baseline/dataset GitHub URL!).\n"
            "   - `dim1_multi_transform=true` ONLY if >=2 distinct analytical transforms are cascaded.\n"
            "4. Return the complete `verified_record` for every paper in the batch plus a short `corrections` list describing any field you changed (empty list if unchanged).\n\n"
            + "\n".join(blocks)
        )

        last_err = None
        for attempt in range(2):
            try:
                res = await agent(
                    prompt,
                    schema=VERIFY_BATCH_SCHEMA,
                    role=f"Verify {uids_str}",
                    type_name="research",
                    model=model_tier,
                )
                saved = []
                for item in res.get("results", []):
                    uid = item["uid"]
                    vrec = item["verified_record"]
                    vrec["uid"] = uid
                    vrec["_stage2_corrections"] = item.get("corrections", [])
                    atomic_write_json(os.path.join(VER_DIR, f"{uid}.json"), vrec)
                    saved.append((uid, len(item.get("corrections", []))))
                return {"batch": bidx, "ok": True, "saved": saved}
            except Exception as e:
                last_err = str(e)
        return {"batch": bidx, "ok": False, "error": last_err, "uids": [x["uid"] for x in items]}

    ver_ok = 0
    corr_papers = 0
    ver_fail = []
    ver_wave_size = 12
    for wi in range(0, len(batches), ver_wave_size):
        wave = [(wi + j, batches[wi + j]) for j in range(min(ver_wave_size, len(batches) - wi))]
        log(f"  [Verify Wave {wi//ver_wave_size + 1}/{(len(batches)+ver_wave_size-1)//ver_wave_size}] Running {len(wave)} verifier batches...")
        results = await parallel(wave, verify_batch)
        for r in results:
            if r["ok"]:
                for uid, nc in r["saved"]:
                    ver_ok += 1
                    if nc > 0:
                        corr_papers += 1
            else:
                ver_fail.append(r)
        log(f"  -> Cumulative verified this run: {ver_ok}/{len(raw_ready)} (corrected: {corr_papers}, failed batches: {len(ver_fail)})")

    log(f"Stage 2 finished: verified={ver_ok}, papers_corrected={corr_papers}, failed_batches={len(ver_fail)}")
    if ver_fail:
        log("Stage 2 failures:", json.dumps(ver_fail[:10]))

# Final disk inventory
n_raw = len([f for f in os.listdir(RAW_DIR) if f.endswith(".json")])
n_ver = len([f for f in os.listdir(VER_DIR) if f.endswith(".json")])
log(f"FINAL DISK STATE: raw={n_raw}/{len(ext_index)}, verified={n_ver}/{len(ext_index)}")
print(json.dumps({"raw_done": n_raw, "verified_done": n_ver, "total_extracted_texts": len(ext_index)}))
