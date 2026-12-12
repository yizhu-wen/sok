#!/usr/bin/env python3
"""
Step 3: Objective Venue Ranking Verification (ICORE 2026 + SCImago SJR 2025) +
Significance Criteria + Topic Criteria Screening + Preliminary P0 Metadata Extraction.

Outputs:
  - processed/all_candidates_ranked_screened.json  (full auditable table of all 1,022 candidates)
  - processed/all_candidates_ranked_screened.csv
  - processed/included_methods.csv                 (final robust audio watermarking methods)
  - processed/included_surveys.csv                 (surveys / SoKs)
  - processed/included_benchmarks_attacks.csv      (benchmarks & attack studies)
  - processed/excluded_after_significance.csv      (explicit boundary & topic exclusions with reasons)
  - processed/unmatched_venues_audit.csv           (audit check for any unmatched venue)
"""

import csv
import json
import os
import re
from collections import Counter, defaultdict

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
CAND_PATH = os.path.join(BASE_DIR, "processed", "candidates_prescreened.json")
ICORE_PATH = os.path.join(BASE_DIR, "reference", "icore2026.csv")
SJR_PATH = os.path.join(BASE_DIR, "reference", "sjr_2025_quartiles.csv")
OUT_DIR = os.path.join(BASE_DIR, "processed")

CURRENT_YEAR_FLOAT = 2026.9  # Nov 30, 2026


def norm_str(s):
    s = (s or "").lower()
    s = re.sub(r"\b(19|20)\d{2}\b", " ", s)
    s = re.sub(r"\bproceedings of (the )?", " ", s)
    s = re.sub(r"\b\d+(st|nd|rd|th)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def clean_issn(issn):
    return re.sub(r"[^0-9xX]", "", (issn or "")).upper()


def load_icore():
    by_acro = {}
    by_norm = {}
    with open(ICORE_PATH, encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if len(row) < 5:
                continue
            title = row[1].strip()
            acro = row[2].strip()
            rank = row[4].strip()
            if acro:
                by_acro[acro.lower()] = (acro, title, rank)
            if title:
                by_norm[norm_str(title)] = (acro, title, rank)
    return by_acro, by_norm


def load_sjr():
    by_issn = {}
    by_norm = {}
    with open(SJR_PATH, encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            title = (row.get("Title") or "").strip()
            q = (row.get("best_quartile") or "").strip()
            sjr = row.get("SJR") or ""
            issns_raw = (row.get("Issn") or "").split(",")
            info = (title, q, sjr)
            for iss in issns_raw:
                ci = clean_issn(iss)
                if len(ci) == 8:
                    by_issn[ci] = info
            if title:
                by_norm[norm_str(title)] = info
    return by_issn, by_norm


# Canonical regex patterns for top CS/Security/ML/Audio conferences whose proceedings titles vary across IEEE/ACM/OpenAlex/Crossref
CONF_PATTERNS = [
    (re.compile(r"ieee symposium on security and privacy|\bs&p\b.*security|oakland", re.I), "IEEE S&P", "A*"),
    (re.compile(r"usenix security", re.I), "USENIX Security", "A*"),
    (re.compile(r"network and distributed system security|\bndss\b", re.I), "NDSS", "A*"),
    (re.compile(r"acm.*asia.*computer and communications security|\basiaccs\b", re.I), "AsiaCCS", "A"),
    (re.compile(r"computer and communications security|\bacm ccs\b", re.I), "ACM CCS", "A*"),
    (re.compile(r"european symposium on security and privacy|euros&p", re.I), "EuroS&P", "A"),
    (re.compile(r"annual computer security applications|\bacsac\b", re.I), "ACSAC", "A"),
    (re.compile(r"international conference on machine learning|\bicml\b", re.I), "ICML", "A*"),
    (re.compile(r"neural information processing systems|\bneurips\b|\bnips\b", re.I), "NeurIPS", "A*"),
    (re.compile(r"international conference on learning representations|\biclr\b", re.I), "ICLR", "A*"),
    (re.compile(r"aaai conference on artificial intelligence", re.I), "AAAI", "A*"),
    (re.compile(r"international joint conference on artificial intelligence|\bijcai\b", re.I), "IJCAI", "A*"),
    (re.compile(r"computer vision and pattern recognition|\bcvpr\b", re.I), "CVPR", "A*"),
    (re.compile(r"international conference on computer vision|\biccv\b", re.I), "ICCV", "A*"),
    (re.compile(r"european conference on computer vision|\beccv\b", re.I), "ECCV", "A*"),
    (re.compile(r"association for computational linguistics|\bacl\b.*computational linguistics", re.I), "ACL", "A*"),
    (re.compile(r"empirical methods in natural language processing|\bemnlp\b", re.I), "EMNLP", "A*"),
    (re.compile(r"acm.*international conference on multimedia|\bacm mm\b|\bacm multimedia\b", re.I), "ACM MM", "A*"),
    (re.compile(r"international conference on multimedia and expo|\bicme\b", re.I), "ICME", "A"),
    (re.compile(r"\binterspeech\b", re.I), "Interspeech", "A"),
    (re.compile(r"acoustics,? speech,? and signal processing|\bicassp\b", re.I), "ICASSP", "Multiconference"),
    (re.compile(r"international conference on image processing|\bicip\b", re.I), "ICIP", "B"),
    (re.compile(r"information hiding and multimedia security|ih&mmsec", re.I), "IH&MMSec", "C"),
    (re.compile(r"information forensics and security.*workshop|\bwifs\b", re.I), "WIFS", "Unranked"),
    (re.compile(r"european signal processing conference|\beusipco\b", re.I), "EUSIPCO", "Unranked"),
    (re.compile(r"global communications conference|\bglobecom\b", re.I), "GLOBECOM", "B"),
    (re.compile(r"international conference on communications|\bieee icc\b", re.I), "ICC", "B"),
    (re.compile(r"international conference on data engineering|\bicde\b", re.I), "ICDE", "A*"),
    (re.compile(r"acm sigkdd|\bkdd\b", re.I), "KDD", "A*"),
    (re.compile(r"the web conference|\bwww\b.*world wide web", re.I), "WWW", "A*"),
    (re.compile(r"international conference on software engineering|\bicse\b", re.I), "ICSE", "A*"),
    (re.compile(r"trust,? security and privacy in computing|trustcom", re.I), "TrustCom", "C"),
]

# Known journal title aliases that appear slightly differently in OpenAlex/Crossref vs SJR 2025
JOURNAL_ALIASES = {
    "digital signal processing": "digital signal processing a review journal",
    "ieee acm transactions on audio speech and language processing": "ieee acm transactions on audio speech and language processing",
    "ieee transactions on audio speech and language processing": "ieee acm transactions on audio speech and language processing",
    "applied sciences": "applied sciences switzerland",
    "electronics": "electronics switzerland",
    "sensors": "sensors",
    "mathematics": "mathematics",
    "symmetry": "symmetry",
    "entropy": "entropy",
    "information": "information switzerland",
    "future internet": "future internet",
    "computers": "computers",
    "signals": "signals",
    "acoustics": "acoustics",
    "ieee open journal of signal processing": "ieee open journal of signal processing",
    "eurasip journal on audio speech and music processing": "eurasip journal on audio speech and music processing",
    "eurasip journal on information security": "eurasip journal on information security",
    "acm transactions on multimedia computing communications and applications": "acm transactions on multimedia computing communications and applications",
    "computer speech language": "computer speech and language",
    "speech communication": "speech communication",
    "journal of the audio engineering society": "jaes journal of the audio engineering society",
    "journal of the acoustical society of america": "journal of the acoustical society of america",
}


def match_venue_ranking(rec, icore_acro, icore_norm, sjr_issn, sjr_norm):
    """Returns (venue_category, canonical_venue, rank_source, rank_value)."""
    v = (rec.get("venue") or "").strip()
    vt = (rec.get("venue_type") or "").strip().lower()
    issns = rec.get("issns") or []
    if rec.get("issn_l"):
        issns = [rec["issn_l"]] + issns
    acomm = rec.get("arxiv_comment") or ""

    # 1. Check arXiv comment for explicit acceptance to top conference if preprint-only
    if rec.get("is_preprint_only"):
        if acomm:
            for pat, cname, crank in CONF_PATTERNS:
                if pat.search(acomm) and re.search(r"accept|publish|appear|camera|proceeding|oral|poster|spotlight|202\d", acomm, re.I):
                    return ("conference_from_arxiv_comment", cname, "ICORE2026", crank)
        return ("preprint", v or "arXiv", "None", "Preprint")

    # 2. Check known conference patterns first (especially IEEE/ACM/USENIX/ISCA proceedings)
    for pat, cname, crank in CONF_PATTERNS:
        if pat.search(v):
            return ("conference", cname, "ICORE2026", crank)

    # 3. Check ISSN against SJR 2025 (for journals)
    for iss in issns:
        ci = clean_issn(iss)
        if ci in sjr_issn:
            stitle, sq, ssjr = sjr_issn[ci]
            # Exclude book series like LNCS / AISC / SIST / CCIS from counting as Q1/Q2 journals!
            if re.search(r"lecture notes|advances in intelligent|smart innovation|studies in computational|communications in computer|springerbriefs|procedia|journal of physics.*conference|iop conference|aip conference|e3s web|matec web|ceur workshop", v + " " + stitle, re.I):
                return ("proceedings_or_bookseries", v, "ExcludedSeries", "BookSeries/Workshop")
            return ("journal", stitle, "SJR2025", sq)

    # 4. Check normalized journal title / aliases against SJR 2025
    nv = norm_str(v)
    nv_alias = JOURNAL_ALIASES.get(nv, nv)
    if nv_alias in sjr_norm:
        stitle, sq, ssjr = sjr_norm[nv_alias]
        if re.search(r"lecture notes|advances in intelligent|smart innovation|studies in computational|communications in computer|springerbriefs|procedia|journal of physics.*conference|iop conference|aip conference", v + " " + stitle, re.I):
            return ("proceedings_or_bookseries", v, "ExcludedSeries", "BookSeries/Workshop")
        return ("journal", stitle, "SJR2025", sq)

    # 5. Check normalized title / acronym against ICORE 2026
    if nv in icore_norm:
        acro, ctitle, crank = icore_norm[nv]
        return ("conference", acro or ctitle, "ICORE2026", crank)
    # Check acronym inside parentheses e.g. "(ICME)"
    paren = re.findall(r"\(([A-Za-z0-9&\- ]{2,15})\)", v)
    for p in paren:
        pl = p.strip().lower()
        if pl in icore_acro:
            acro, ctitle, crank = icore_acro[pl]
            return ("conference", acro, "ICORE2026", crank)

    return (vt or "unknown", v, "Unmatched", "Unranked")


def classify_topic(rec):
    """Apply Topic Criteria (Section 2.2) + Appendix C Boundary Screening."""
    title = rec.get("title") or ""
    ab = rec.get("abstract") or ""
    tl = title.lower()
    text = (title + " " + ab).lower()

    # Non-research artifacts (errata, book chapters/frontmatter, tutorials, datasets, call for papers, theses)
    if re.search(r"\b(erratum|corrigendum|retraction|editorial|preface|table of contents|author index|keynote|tutorial on|front matter|proceedings of the)\b", tl):
        return ("EXCLUDED_NON_RESEARCH", "Editorial/erratum/tutorial/frontmatter")
    if rec.get("work_type") in ("dataset", "erratum", "editorial", "paratext", "peer-review"):
        return ("EXCLUDED_NON_RESEARCH", f"Non-paper work_type={rec.get('work_type')}")

    # Clear non-audio primary modality in title (e.g., image/video/text/LLM/3D/ECG/EEG/database/graph watermarking)
    if re.search(r"\b(image watermarking|video watermarking|text watermarking|llm watermarking|language model watermarking|3d watermarking|mesh watermarking|database watermarking|point cloud|ecg|eeg|medical image|radiology|ct image|mri|software watermarking|code watermarking|rag |model watermarking for image)\b", tl):
        # Exception: multimedia / AI surveys covering audio
        if not re.search(r"\b(survey|review|sok|overview)\b", tl):
            return ("EXCLUDED_NON_AUDIO", "Primary modality is not audio")

    # Surveys / Reviews / SoKs
    if re.search(r"\b(survey|review|systematic review|literature review|sok:|state of the art|state-of-the-art|comprehensive overview|taxonomy of)\b", tl):
        # Make sure it is actually about watermarking
        if "watermark" in tl:
            # Exclude pure image/video/text surveys that slipped in
            if re.search(r"\b(image|video|text|llm|3d|medical|dna)\b", tl) and not re.search(r"\b(audio|speech|voice|music|multimedia|artificial intelligence|ai-generated|generative)\b", tl):
                return ("EXCLUDED_NON_AUDIO", "Non-audio survey")
            return ("INCLUDED_SURVEY", "Survey/Review/SoK on audio or multimedia/AI watermarking")

    # Boundary Terms (Appendix C): Fragile / Semi-fragile / Tamper-only / Zero-watermarking
    if re.search(r"\b(fragile|semi-fragile|semifragile|zero-watermark|zero watermark|tamper detection|tamper localization|integrity verification|authentication only)\b", tl):
        # Keep only if title explicitly ALSO says robust ownership/copyright/dual watermarking; otherwise boundary-excluded
        if not re.search(r"\b(dual|multipurpose|multi-purpose|copyright.*tamper|robust.*fragile)\b", tl):
            return ("EXCLUDED_BOUNDARY_FRAGILE_ZERO", "Appendix C boundary: fragile/semi-fragile/zero-watermarking or tamper-only")

    # Steganography / Coverless / Secret-sharing / Encryption-only (not robust watermarking)
    if re.search(r"\b(steganograph|coverless|secret sharing|audio encryption|speech encryption|voice encryption)\b", tl) and "watermark" not in tl:
        return ("EXCLUDED_STEGANOGRAPHY_OR_OTHER", "Steganography or encryption without robust watermarking")
    if re.search(r"\b(audio steganography|speech steganography)\b", tl) and not re.search(r"\b(robust.*watermark|watermark.*robust)\b", text):
        return ("EXCLUDED_STEGANOGRAPHY_OR_OTHER", "Audio steganography (not robust watermarking)")

    # Non-content acoustic / hardware / localization / ultrasonic communication / radar / sonar / underwater
    if re.search(r"\b(underwater|sonar|radar|indoor localization|ranging|positioning|lidar|physical unclonable|puf|cyber-physical|control system|industrial control|smart grid|plc|scada|sensor spoofing|wireless communication|radio frequency|rf fingerprint|replay attack detection in cyber)\b", tl):
        return ("EXCLUDED_NON_CONTENT_ACOUSTIC", "Non-content acoustic/CPS/underwater/hardware watermarking")

    # Benchmarks / Empirical Evaluations / Removal Attack Studies / Impact Analyses
    if re.search(r"\b(benchmark|bench:|assessment of audio watermarking|evaluating.*watermark|evaluation of.*watermark|limitations of.*watermark|watermarks are shallow|watermark removal|removing.*watermark|attacking.*watermark|evading.*watermark|forging.*watermark|breaking.*watermark|impact of audio watermarking|comparative study on proactive|subjective speech quality|rethinking.*watermark)\b", tl):
        return ("INCLUDED_BENCHMARK_OR_ATTACK", "Audio watermark benchmark, robustness evaluation, or removal/forgery attack study")
    if re.search(r"\b(removal attack|spoofing attack|adversarial attack against.*watermark|black-box.*attack.*watermark|benchmarking robustness)\b", tl):
        return ("INCLUDED_BENCHMARK_OR_ATTACK", "Audio watermark attack or benchmark study")

    # Model watermarking (watermarking ASR/TTS/audio neural network weights rather than audio content)
    if re.search(r"\b(watermarking.*(neural network|model|asr model|speech recognition model|deep neural)|backdoor.*watermark|dataset copyright protection|voice dataset.*watermark)\b", tl):
        # Note: distinguish dataset/model watermarking vs content watermarking; wait: dataset watermarking like Guo USENIX'25 embeds watermark into voice audio for copyright protection!
        if re.search(r"dataset|voice|speech|audio", tl) and not re.search(r"\b(weights|parameter|pruning|federated learning)\b", tl):
            return ("INCLUDED_METHOD", "Audio/voice content or dataset protection watermarking method")
        return ("EXCLUDED_MODEL_WATERMARK", "Model weight/parameter watermarking rather than audio content watermarking")

    # Check if paper actually proposes/studies robust audio content watermarking
    if "watermark" in tl or re.search(r"(audio|speech|voice|music|acoustic|timbre|vocoder|deepfake).{0,35}watermark", text):
        # Check abstract for fragile/zero if not in title
        if re.search(r"\b(fragile audio watermark|zero-watermarking scheme|audio zero-watermarking|fragile speech watermark)\b", ab.lower()) and not re.search(r"\brobust\b", tl):
            return ("EXCLUDED_BOUNDARY_FRAGILE_ZERO", "Abstract indicates fragile/zero watermarking")
        return ("INCLUDED_METHOD", "Robust audio/speech/voice/music content watermarking method")

    return ("EXCLUDED_OFF_TOPIC", "Does not propose robust audio content watermarking")


def extract_p0_metadata(rec):
    """Extract preliminary P0 taxonomy dimensions from title + abstract."""
    text = ((rec.get("title") or "") + " " + (rec.get("abstract") or "")).lower()

    # 1. Design Paradigm: AI-based vs Traditional
    ai_kw = re.findall(
        r"\b(deep learning|neural network|deep neural|dnn|cnn|convolutional|encoder-decoder|encoder and decoder|invertible neural|inn\b|transformer|attention|cross-attention|gan\b|generative adversarial|diffusion|autoencoder|codec|encodec|vocoder|hifi-gan|adversarial optimization|end-to-end|learning-based|deep audio|deep speech|neural audio|neural speech|stegaformer|latent space|latent representation|pre-trained|foundation model|wavmark|audioseal|timbre watermark|silentcipher|aware|xattnmark|audiomarknet|dearmark|dear)\b",
        text,
    )
    trad_kw = re.findall(
        r"\b(dwt|discrete wavelet|dct|discrete cosine|dft|fft|fourier|svd|singular value|qim|quantization index|lsb|least significant bit|patchwork|spread spectrum|echo hiding|schur|qr decomposition|norm-space|norm space|chaotic|arnold|lifting wavelet|lwt|stft|phase coding|phase shifting|cepstral|cepstrum|empirical mode|emd|hilbert|charlier|moment transform|bch|reed-solomon|m-sequence|synchronization code|psychoacoustic)\b",
        text,
    )
    if ai_kw and not trad_kw:
        paradigm = "AI-Based"
    elif ai_kw and trad_kw:
        # Neural methods often operate on STFT/DWT/DCT/QIM; check strong neural indicators
        if re.search(r"\b(deep learning|neural network|deep neural|encoder-decoder|invertible neural|transformer|cross-attention|autoencoder|neural audio|deep audio|deep speech|vocoder|end-to-end|learning-based|adversarial optimization|latent)\b", text):
            paradigm = "AI-Based"
        else:
            paradigm = "Traditional"
    elif trad_kw:
        paradigm = "Traditional"
    else:
        paradigm = "Unspecified (Needs Full-Text Check)"

    # 2. Embedding Domain
    domains = []
    if re.search(r"\b(latent|encodec|codec|token|rvq|quantizer|neural representation)\b", text):
        domains.append("Latent/Codec/Token")
    if re.search(r"\b(stft|spectrogram|mel-spectrogram|mel spectrogram|magnitude spectrum|phase spectrum|time-frequency)\b", text):
        domains.append("STFT/Spectrogram")
    if re.search(r"\b(dwt|wavelet|lwt|dtcwt|swt|wpt)\b", text):
        domains.append("Wavelet(DWT/LWT)")
    if re.search(r"\b(dct|discrete cosine)\b", text):
        domains.append("DCT")
    if re.search(r"\b(fft|dft|fourier|frequency domain|spectral)\b", text):
        domains.append("FFT/DFT/Freq")
    if re.search(r"\b(svd|singular value|schur|qr decomposition|matrix)\b", text):
        domains.append("Matrix(SVD/QR/Schur)")
    if re.search(r"\b(time domain|time-domain|waveform|lsb|echo hiding|sample-level|localized)\b", text):
        domains.append("Time/Waveform")

    if not domains:
        domain_coarse = "Unspecified"
        domain_detail = "Unspecified"
    else:
        domain_detail = "+".join(domains[:3])
        if "Latent/Codec/Token" in domains:
            domain_coarse = "Latent/Token"
        elif any(d in domains for d in ("STFT/Spectrogram", "Wavelet(DWT/LWT)", "DCT", "FFT/DFT/Freq", "Matrix(SVD/QR/Schur)")):
            domain_coarse = "Transform"
        else:
            domain_coarse = "Time"

    # 3. Target Modality
    mods = []
    if re.search(r"\b(speech|spoken|speaker|voice|tts|vc\b|voice cloning|vocoder|deepfake speech|talker)\b", text):
        mods.append("Speech")
    if re.search(r"\b(music|song|singing|singer|musical|melody)\b", text):
        mods.append("Music")
    if not mods:
        mods.append("General Audio")

    # 4. Security / Application Focus
    apps = []
    if re.search(r"\b(deepfake|ai-generated|synthetic|voice cloning|spoofing|proactive detection|tts|generative)\b", text):
        apps.append("AI-Gen/Deepfake/Cloning")
    if re.search(r"\b(re-recording|over-the-air|over the air|air channel|recaptur|physical|loudspeaker|microphone|acoustic channel)\b", text):
        apps.append("Physical/Over-the-Air")
    if re.search(r"\b(desynchronization|synchronization|cropping|time-scale|tsm|pitch|jitter|cutting)\b", text):
        apps.append("Desync/Cropping")
    if re.search(r"\b(copyright|ownership|intellectual property|provenance|attribution|piracy)\b", text):
        apps.append("Copyright/Provenance")
    if not apps:
        apps.append("General Robustness")

    # 5. Open-source hint
    has_code = bool(re.search(r"(github\.com|gitlab\.com|huggingface\.co|code is available|code will be|open-source|open source|project page|https?://)", text))

    # 6. Recency tag
    yr = rec.get("year") or 0
    dt = rec.get("date") or ""
    is_new_2025_2026 = yr >= 2025
    is_post_jun2026 = (yr == 2026 and dt >= "2026-06-01")

    return {
        "paradigm": paradigm,
        "domain_coarse": domain_coarse,
        "domain_detail": domain_detail,
        "modality": "/".join(mods),
        "app_focus": "; ".join(apps),
        "code_hint": has_code,
        "is_new_2025_2026": is_new_2025_2026,
        "is_post_jun2026": is_post_jun2026,
    }


def main():
    icore_acro, icore_norm = load_icore()
    sjr_issn, sjr_norm = load_sjr()
    with open(CAND_PATH, encoding="utf-8") as f:
        cands = json.load(f)

    # Known evaluated open-source preprints from manuscript (so they are tracked explicitly)
    EVAL_PREPRINTS = ["wavmark", "aware: audio watermarking"]

    enriched = []
    unmatched_venues = Counter()

    for rec in cands:
        vcat, cvenue, rsrc, rval = match_venue_ranking(rec, icore_acro, icore_norm, sjr_issn, sjr_norm)
        yr = rec.get("year") or 2026
        cits = rec.get("citations") or 0
        age = max(1.0, CURRENT_YEAR_FLOAT - yr)
        cpy = round(cits / age, 2)

        # Significance Criteria Decision
        tl = (rec.get("title") or "").lower()
        is_eval_preprint = any(k in tl for k in EVAL_PREPRINTS)

        sig_pass = False
        sig_tier = "FAIL_SIGNIFICANCE"
        if vcat in ("conference", "conference_from_arxiv_comment") and rval in ("A*", "A"):
            sig_pass = True
            sig_tier = f"PASS_CORE_{rval}" if vcat == "conference" else f"PASS_ARXIV_ACCEPTED_CORE_{rval}"
        elif vcat == "conference" and cvenue == "ICASSP":
            sig_pass = True
            sig_tier = "PASS_ICASSP_MULTICONF"
        elif vcat == "journal" and rval in ("Q1", "Q2"):
            sig_pass = True
            sig_tier = f"PASS_SJR_{rval}"
        elif not rec.get("is_preprint_only") and cpy > 10.0:
            sig_pass = True
            sig_tier = "PASS_PEER_REVIEWED_GT10CPY"
        elif rec.get("is_preprint_only") and (cpy > 10.0 or is_eval_preprint):
            sig_pass = True
            sig_tier = "PASS_PREPRINT_HIGH_IMPACT_OR_EVAL"
        else:
            if rsrc == "Unmatched" and not rec.get("is_preprint_only"):
                unmatched_venues[(rec.get("venue") or "", rec.get("venue_type") or "", ";".join(rec.get("issns") or []))] += 1

        topic_cat, topic_reason = classify_topic(rec)
        p0 = extract_p0_metadata(rec)

        final_status = "EXCLUDED_SIGNIFICANCE"
        if sig_pass:
            final_status = topic_cat

        enriched.append({
            **rec,
            "venue_category": vcat,
            "canonical_venue": cvenue,
            "rank_source": rsrc,
            "rank_value": rval,
            "cites_per_year": cpy,
            "sig_pass": sig_pass,
            "sig_tier": sig_tier,
            "topic_category": topic_cat,
            "topic_reason": topic_reason,
            "final_status": final_status,
            **p0,
        })

    # Stats summary
    print("=== PRISMA SCREENING SUMMARY (2017 - Nov 2026) ===")
    print(f"Total pre-screened audio-watermark candidates: {len(enriched)}")
    sig_passed = [r for r in enriched if r["sig_pass"]]
    print(f"Passed Significance Criteria: {len(sig_passed)} (Failed: {len(enriched) - len(sig_passed)})")
    print("  Significance tier breakdown:", Counter(r["sig_tier"] for r in sig_passed))
    print("\nFinal status after Topic Criteria (among Significance-passing):")
    for k, v in Counter(r["final_status"] for r in sig_passed).most_common():
        print(f"  {k:35s}: {v}")

    methods = [r for r in sig_passed if r["final_status"] == "INCLUDED_METHOD"]
    methods_strict_no_icassp_no_pre = [r for r in methods if r["sig_tier"] not in ("PASS_ICASSP_MULTICONF", "PASS_PREPRINT_HIGH_IMPACT_OR_EVAL")]
    methods_pr_with_icassp = [r for r in methods if r["sig_tier"] != "PASS_PREPRINT_HIGH_IMPACT_OR_EVAL"]
    surveys = [r for r in sig_passed if r["final_status"] == "INCLUDED_SURVEY"]
    benchmarks = [r for r in sig_passed if r["final_status"] == "INCLUDED_BENCHMARK_OR_ATTACK"]

    print(f"\n--- INCLUDED METHODS BREAKDOWN ---")
    print(f"  Total INCLUDED_METHOD (all passing tiers):                  {len(methods)}")
    print(f"  Peer-reviewed ONLY (incl. ICASSP, excl. unpub preprints):   {len(methods_pr_with_icassp)}")
    print(f"  Strict CORE A*/A + SJR Q1/Q2 + >10c/yr (excl. ICASSP<10c):  {len(methods_strict_no_icassp_no_pre)}")
    print(f"  INCLUDED_SURVEY:                                            {len(surveys)}")
    print(f"  INCLUDED_BENCHMARK_OR_ATTACK:                               {len(benchmarks)}")

    print("\n--- METHODS BY YEAR ---")
    for y in range(2017, 2027):
        ym = [r for r in methods if r["year"] == y]
        ai_c = sum(1 for r in ym if r["paradigm"] == "AI-Based")
        tr_c = sum(1 for r in ym if r["paradigm"] == "Traditional")
        un_c = len(ym) - ai_c - tr_c
        print(f"  {y}: total={len(ym):3d} | AI={ai_c:2d} | Trad={tr_c:2d} | Unspec={un_c:2d}")

    print("\n--- TOP 25 UNMATCHED VENUES (Audit for false negatives) ---")
    for (vn, vt, iss), cnt in unmatched_venues.most_common(25):
        print(f"  [{cnt:2d}] ({vt or '?':11s}) {vn[:65]} | issn={iss[:20]}")

    # Save outputs
    with open(os.path.join(OUT_DIR, "all_candidates_ranked_screened.json"), "w", encoding="utf-8") as f:
        json.dump(enriched, f, ensure_ascii=False, indent=1)

    csv_fields = [
        "uid", "year", "date", "title", "authors_str", "canonical_venue", "venue", "venue_category",
        "rank_source", "rank_value", "citations", "cites_per_year", "sig_tier", "final_status",
        "topic_reason", "paradigm", "domain_coarse", "domain_detail", "modality", "app_focus",
        "code_hint", "is_new_2025_2026", "is_post_jun2026", "doi", "sources_str", "search_ids_str"
    ]

    def write_csv(filename, rows):
        with open(os.path.join(OUT_DIR, filename), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=csv_fields)
            w.writeheader()
            for r in sorted(rows, key=lambda x: (-int(x.get("year") or 0), -int(x.get("citations") or 0))):
                out = {k: r.get(k, "") for k in csv_fields}
                out["authors_str"] = "; ".join((r.get("authors") or [])[:5])
                out["sources_str"] = ";".join(r.get("sources") or [])
                out["search_ids_str"] = ";".join(r.get("search_ids") or [])
                w.writerow(out)

    write_csv("all_candidates_ranked_screened.csv", enriched)
    write_csv("included_methods.csv", methods)
    write_csv("included_surveys.csv", surveys)
    write_csv("included_benchmarks_attacks.csv", benchmarks)
    write_csv("excluded_after_significance.csv", [r for r in sig_passed if r["final_status"].startswith("EXCLUDED")])

    with open(os.path.join(OUT_DIR, "unmatched_venues_audit.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["count", "venue_type", "venue", "issns"])
        for (vn, vt, iss), cnt in unmatched_venues.most_common():
            w.writerow([cnt, vt, vn, iss])


if __name__ == "__main__":
    main()
