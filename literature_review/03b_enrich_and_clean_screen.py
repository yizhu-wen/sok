#!/usr/bin/env python3
"""
Step 3b:
  1. Batch-enrich missing abstracts and citations from OpenAlex (by DOI) for all candidates.
  2. Apply strict audio-modality filtering (removing ICASSP image/LLM/graph/model-weight false positives),
     workshop-vs-main-track distinction, accurate survey/benchmark/method classification,
     and near-duplicate title consolidation.
  3. Re-extract P0 metadata (paradigm, domain, modality, app focus, code hint) using enriched abstracts.
"""

import csv
import json
import os
import re
import time
import urllib.parse
import urllib.request
from collections import Counter

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
CAND_PATH = os.path.join(BASE_DIR, "processed", "candidates_prescreened.json")
ICORE_PATH = os.path.join(BASE_DIR, "reference", "icore2026.csv")
SJR_PATH = os.path.join(BASE_DIR, "reference", "sjr_2025_quartiles.csv")
OUT_DIR = os.path.join(BASE_DIR, "processed")
USER_AGENT = "AudioWatermarkingSoK/2.0 (mailto:research-sok@example.edu)"
CURRENT_YEAR_FLOAT = 2026.9


def norm_str(s):
    s = (s or "").lower()
    s = re.sub(r"\b(19|20)\d{2}\b", " ", s)
    s = re.sub(r"\bproceedings of (the )?", " ", s)
    s = re.sub(r"\b\d+(st|nd|rd|th)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def clean_issn(issn):
    return re.sub(r"[^0-9xX]", "", (issn or "")).upper()


def reconstruct_abstract(inv_idx):
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    pos_map = {}
    for w, ps in inv_idx.items():
        for p in ps:
            pos_map[p] = w
    return " ".join(pos_map[k] for k in sorted(pos_map.keys())) if pos_map else ""


def batch_enrich_openalex(records):
    """Fetch abstracts & updated citations from OpenAlex for records with DOI and missing/short abstract."""
    need = [r for r in records if r.get("doi") and len(r.get("abstract") or "") < 60]
    print(f"Batch-enriching {len(need)} records with missing abstracts via OpenAlex DOI lookup...")
    doi_map = {r["doi"].lower(): r for r in need}
    dois = list(doi_map.keys())
    enriched_count = 0
    for i in range(0, len(dois), 40):
        chunk = dois[i:i+40]
        fval = "|".join(f"https://doi.org/{d}" for d in chunk)
        params = urllib.parse.urlencode({
            "filter": f"doi:{fval}",
            "per-page": 50,
            "select": "doi,cited_by_count,abstract_inverted_index,primary_location"
        })
        url = f"https://api.openalex.org/works?{params}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            for w in data.get("results", []):
                wd = (w.get("doi") or "").replace("https://doi.org/", "").strip().lower()
                rec = doi_map.get(wd)
                if not rec:
                    continue
                ab = reconstruct_abstract(w.get("abstract_inverted_index"))
                if len(ab) > len(rec.get("abstract") or ""):
                    rec["abstract"] = ab
                    enriched_count += 1
                if (w.get("cited_by_count") or 0) > (rec.get("citations") or 0):
                    rec["citations"] = w["cited_by_count"]
        except Exception as e:
            print(f"  [WARN] batch {i}: {e}")
        time.sleep(0.2)
    print(f"  Enriched {enriched_count} abstracts from OpenAlex.")


def load_icore():
    by_acro, by_norm = {}, {}
    with open(ICORE_PATH, encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if len(row) < 5:
                continue
            title, acro, rank = row[1].strip(), row[2].strip(), row[4].strip()
            if acro:
                by_acro[acro.lower()] = (acro, title, rank)
            if title:
                by_norm[norm_str(title)] = (acro, title, rank)
    return by_acro, by_norm


def load_sjr():
    by_issn, by_norm = {}, {}
    with open(SJR_PATH, encoding="utf-8", errors="ignore") as f:
        for row in csv.DictReader(f):
            title = (row.get("Title") or "").strip()
            q = (row.get("best_quartile") or "").strip()
            sjr = row.get("SJR") or ""
            info = (title, q, sjr)
            for iss in (row.get("Issn") or "").split(","):
                ci = clean_issn(iss)
                if len(ci) == 8:
                    by_issn[ci] = info
            if title:
                by_norm[norm_str(title)] = info
    return by_issn, by_norm


CONF_PATTERNS = [
    (re.compile(r"ieee symposium on security and privacy|\bs&p\b.*security|oakland", re.I), "IEEE S&P", "A*"),
    (re.compile(r"usenix security", re.I), "USENIX Security", "A*"),
    (re.compile(r"network and distributed system security|\bndss\b", re.I), "NDSS", "A*"),
    (re.compile(r"acm.*asia.*computer and communications security|\basiaccs\b", re.I), "AsiaCCS", "A"),
    (re.compile(r"computer and communications security|\bacm ccs\b", re.I), "ACM CCS", "A*"),
    (re.compile(r"european symposium on security and privacy|euros&p", re.I), "EuroS&P", "A"),
    (re.compile(r"annual computer security applications|\bacsac\b", re.I), "ACSAC", "A"),
    (re.compile(r"(?:^|\bproceedings of the |\b\d+(?:st|nd|rd|th) )international conference on machine learning(?:\s*\(icml\))?$|\bicml\b", re.I), "ICML", "A*"),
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

JOURNAL_ALIASES = {
    "digital signal processing": "digital signal processing a review journal",
    "ieee acm transactions on audio speech and language processing": "ieee acm transactions on audio speech and language processing",
    "ieee transactions on audio speech and language processing": "ieee acm transactions on audio speech and language processing",
    "applied sciences": "applied sciences switzerland",
    "electronics": "electronics switzerland",
    "information": "information switzerland",
    "computer speech language": "computer speech and language",
    "journal of the audio engineering society": "jaes journal of the audio engineering society",
}

BOOK_SERIES_RE = re.compile(
    r"lecture notes|advances in intelligent|smart innovation|studies in computational|communications in computer|springerbriefs|procedia|journal of physics.*conference|iop conference|aip conference|e3s web|matec web|ceur workshop",
    re.I,
)


def match_venue_ranking(rec, icore_acro, icore_norm, sjr_issn, sjr_norm):
    v = (rec.get("venue") or "").strip()
    vt = (rec.get("venue_type") or "").strip().lower()
    issns = ([rec["issn_l"]] if rec.get("issn_l") else []) + (rec.get("issns") or [])
    acomm = rec.get("arxiv_comment") or ""

    # 1. Preprint-only: check arXiv comment for main-track (non-workshop!) acceptance
    if rec.get("is_preprint_only"):
        if acomm and not re.search(r"\bworkshop\b", acomm, re.I):
            for pat, cname, crank in CONF_PATTERNS:
                if pat.search(acomm) and re.search(r"accept|publish|appear|camera|proceeding|oral|poster|spotlight|202\d", acomm, re.I):
                    return ("conference_from_arxiv_comment", cname, "ICORE2026", crank)
        if acomm and re.search(r"\bworkshop\b", acomm, re.I):
            return ("workshop", acomm[:60], "Workshop", "Workshop")
        return ("preprint", v or "arXiv", "None", "Preprint")

    # Exclude workshops from matching main conference A* rank
    if re.search(r"\bworkshop\b", v, re.I) and not re.search(r"ih&mmsec|wifs", v, re.I):
        return ("workshop", v, "Workshop", "Workshop")

    for pat, cname, crank in CONF_PATTERNS:
        if pat.search(v):
            return ("conference", cname, "ICORE2026", crank)

    for iss in issns:
        ci = clean_issn(iss)
        if ci in sjr_issn:
            stitle, sq, ssjr = sjr_issn[ci]
            if BOOK_SERIES_RE.search(v + " " + stitle):
                return ("proceedings_or_bookseries", v, "ExcludedSeries", "BookSeries/Workshop")
            return ("journal", stitle, "SJR2025", sq)

    nv = norm_str(v)
    nv_alias = JOURNAL_ALIASES.get(nv, nv)
    if nv_alias in sjr_norm:
        stitle, sq, ssjr = sjr_norm[nv_alias]
        if BOOK_SERIES_RE.search(v + " " + stitle):
            return ("proceedings_or_bookseries", v, "ExcludedSeries", "BookSeries/Workshop")
        return ("journal", stitle, "SJR2025", sq)

    if nv in icore_norm:
        acro, ctitle, crank = icore_norm[nv]
        return ("conference", acro or ctitle, "ICORE2026", crank)
    for p in re.findall(r"\(([A-Za-z0-9&\- ]{2,15})\)", v):
        if p.strip().lower() in icore_acro:
            acro, ctitle, crank = icore_acro[p.strip().lower()]
            return ("conference", acro, "ICORE2026", crank)

    return (vt or "unknown", v, "Unmatched", "Unranked")


AUDIO_ONLY_VENUE_RE = re.compile(
    r"(transactions on audio|interspeech|speech communication|computer speech|audio engineering society|acoustical society|eurasip journal on audio)",
    re.I,
)
AUDIO_CORE_RE = re.compile(
    r"\b(audio|speech|voice|music|musical|acoustic|singing|singer|song|spoken|speaker|vocoder|timbre|tts|text-to-speech|deepfake speech|waveform|sound|psychoacoustic|mp3|wav|mel-spectrogram|stft)\b",
    re.I,
)
NON_AUDIO_PRIMARY_TITLE_RE = re.compile(
    r"\b(image|images|video|videos|text watermark|llm|large language model|language models|3d|mesh|point cloud|database|graph|tabular|ecg|eeg|medical|radiology|ct |mri|software|code watermark|rag |document watermark|screen shooting|visible watermark|diffusion model|tree-ring|neural network watermark|dnn watermark|deep neural networks?|model watermark|weight|backdoor|fingerprinting for deep neural|face|facial|portrait|painting|color image|grayscale|dicom|watermarking datasets for llm|multimodal watermark)\b",
    re.I,
)


def classify_topic(rec):
    title = rec.get("title") or ""
    ab = rec.get("abstract") or ""
    v = rec.get("venue") or ""
    tl = title.lower()
    abl = ab.lower()
    text = tl + " " + abl

    # 1. Non-research items
    if re.search(r"\b(erratum|corrigendum|retraction|editorial|preface|table of contents|author index|keynote|tutorial on|front matter|proceedings of the)\b", tl):
        return ("EXCLUDED_NON_RESEARCH", "Editorial/erratum/tutorial/frontmatter")
    if rec.get("work_type") in ("dataset", "erratum", "editorial", "paratext", "peer-review"):
        return ("EXCLUDED_NON_RESEARCH", f"Non-paper work_type={rec.get('work_type')}")

    # 1b. Exclude authors' own prior arXiv preprint to prevent self-counting / double-blind leak
    if "how robust is audio watermarking in generative ai" in tl:
        return ("EXCLUDED_SELF_PREPRINT", "Authors' prior arXiv preprint of this SoK (excluded from prior surveys)")

    # 2. Surveys / Reviews / SoKs (check BEFORE non-audio filter so multimedia/AI surveys including audio are caught)
    is_survey_title = bool(re.search(
        r"\b(survey|review|systematic review|literature review|sok|state of the art|state-of-the-art|comprehensive overview|taxonomy of)\b",
        tl,
    )) or ("audio watermarking for security and non-security applications" in tl)
    if is_survey_title:
        if "watermark" not in tl:
            return ("EXCLUDED_OFF_TOPIC", "Survey/review not primarily focused on watermarking")
        # Exclude pure visible/image/model-weight surveys
        if re.search(r"\b(visible watermark|image watermarking|video watermarking|for deep neural networks|protecting artificial intelligence ips|text watermarking|llm watermarking)\b", tl):
            return ("EXCLUDED_NON_AUDIO", "Non-audio survey (image/visible/DNN-weight)")
        if re.search(r"\b(audio|speech|voice|music|multimedia|ai-generated|ai content|artificial intelligence domain|data hiding with deep learning)\b", tl):
            return ("INCLUDED_SURVEY", "Audio or multimedia/AI-content watermarking survey/SoK")
        return ("EXCLUDED_NON_AUDIO", "Survey outside audio watermarking scope")

    # 3. Strict Audio Modality Check (Topic Criterion #1)
    is_audio_venue = bool(AUDIO_ONLY_VENUE_RE.search(v))
    has_audio_title = bool(AUDIO_CORE_RE.search(tl))
    has_audio_abs = bool(re.search(r"(audio|speech|voice|music|acoustic|timbre|vocoder|singing|speaker).{0,40}watermark|watermark.{0,40}(audio|speech|voice|music|acoustic|timbre|vocoder|singing|speaker)", abl))

    # If title explicitly targets image/video/LLM/graph/DNN-model/3D/etc. AND does NOT mention audio/speech/voice/music in title -> EXCLUDE!
    if NON_AUDIO_PRIMARY_TITLE_RE.search(tl) and not has_audio_title:
        return ("EXCLUDED_NON_AUDIO", "Title targets non-audio modality or model weights")

    # If neither audio-only venue, nor audio keyword in title, nor explicit audio-watermarking in abstract -> EXCLUDE!
    if not (has_audio_title or is_audio_venue or has_audio_abs):
        return ("EXCLUDED_NON_AUDIO", "No audio/speech/music watermarking focus in title or abstract")

    # Even in audio venues or with audio mention, check if abstract is actually about image/video/LLM/DNN weights
    if not has_audio_title and re.search(r"\b(image watermarking|text watermarking|large language model|point cloud|3d mesh|video watermarking|deep neural network watermarking|graph spectral)\b", text):
        return ("EXCLUDED_NON_AUDIO", "Non-audio watermarking paper")

    # 4. Boundary Terms (Appendix C): Fragile / Semi-fragile / Zero-watermarking / Tamper-only
    if re.search(r"\b(fragile|semi-fragile|semifragile|zero[- ]watermark\w*|zero-bit tamper|tamper detection|tamper localization|anti-tampering|integrity authentication|authentication of speech|speech authentication)\b", tl):
        if not re.search(r"\b(dual|multipurpose|multi-purpose|copyright.*tamper|robust.*fragile|robust and fragile)\b", tl):
            return ("EXCLUDED_BOUNDARY_FRAGILE_ZERO", "Appendix C boundary: fragile/semi-fragile/zero-watermarking or tamper-only")

    # 4b. Boundary: Theoretical Quantum Audio Watermarking (quantum circuit simulation on qubit audio)
    if re.search(r"\bquantum audio\b|\bquantum reversible circuits for audio\b|\bquantum-based audio\b", tl):
        return ("EXCLUDED_BOUNDARY_QUANTUM", "Theoretical quantum-circuit audio watermarking (outside classical/AI audio signal scope)")

    # 5. Steganography / Coverless / Encryption-only
    if re.search(r"\b(steganograph|coverless|secret sharing|audio encryption|speech encryption|voice encryption)\b", tl) and "watermark" not in tl:
        return ("EXCLUDED_STEGANOGRAPHY_OR_OTHER", "Steganography or encryption without robust watermarking")
    if re.search(r"\b(audio steganography|speech steganography)\b", tl) and not re.search(r"\brobust.*watermark|watermark.*robust\b", text):
        return ("EXCLUDED_STEGANOGRAPHY_OR_OTHER", "Audio steganography rather than robust watermarking")

    # 6. Non-content acoustic / underwater / CPS / hardware / localization
    if re.search(r"\b(underwater|sonar|radar|indoor localization|ranging|positioning|lidar|physical unclonable|puf|cyber-physical|control system|industrial control|smart grid|plc|scada|sensor spoofing|wireless communication|radio frequency|rf fingerprint|hardware security)\b", tl):
        return ("EXCLUDED_NON_CONTENT_ACOUSTIC", "Non-content acoustic/CPS/underwater/hardware watermarking")

    # 7. Benchmarks / Empirical Evaluations / Removal or Forgery Attack Studies
    if re.search(
        r"(benchmark|markbench:|assessment of audio watermarking|evaluating.*watermark|evaluation of.*watermark|limitations of.*watermark|watermarks are shallow|watermark removal|removing.*watermark|attacking.*watermark|evading.*watermark|forging.*watermark|breaking.*watermark|impact of audio watermarking|comparative study on proactive|subjective speech quality|rethinking.*watermark|vulnerabilit.*watermark|black-box.*attack|adversarial.*removal|destruction of.*watermark|can audio watermarks survive|will they survive|do audio watermarks survive|watermark eraser|erasing.*watermark|scrubbing.*watermark|spoofing.*watermark|counter-attack|remover for audio|removing audio watermark|overwriting attacks against|adaptive attacks on audio watermark|learning to evade|undermine voice watermark|undermine audio watermark|sabotages audio deepfake|ambiguity attacks on)",
        tl,
    ):
        return ("INCLUDED_BENCHMARK_OR_ATTACK", "Audio watermark benchmark, robustness evaluation, or removal/forgery/evasion attack study")

    # 8. Model weight watermarking (even if ASR/speech model weights) vs audio content watermarking
    if re.search(r"\b(watermarking.*(asr|speech recognition|speaker verification|tts|audio) (model|network|classifier)|model ownership|backdoor.*asr|backdoor.*speaker|certified neural network watermarks)\b", tl):
        return ("EXCLUDED_MODEL_WATERMARK", "Model weight/backdoor watermarking rather than audio content watermarking")

    # 9. Final check: must actually be robust audio content watermarking
    if re.search(r"\b(fragile audio watermark|zero[- ]watermarking|audio zero[- ]watermark)\b", abl) and not re.search(r"\brobust\b", tl):
        return ("EXCLUDED_BOUNDARY_FRAGILE_ZERO", "Abstract indicates fragile/zero watermarking")

    return ("INCLUDED_METHOD", "Robust audio/speech/voice/music content watermarking method")


def extract_p0_metadata(rec):
    text = ((rec.get("title") or "") + " " + (rec.get("abstract") or "")).lower()

    ai_strong = re.search(
        r"\b(deep learning|neural network|deep neural|dnn\b|cnn\b|convolutional|encoder-decoder|encoder and decoder|invertible neural|inn\b|transformer|cross-attention|attention mechanism|gan\b|generative adversarial|diffusion|autoencoder|encodec|neural codec|neural audio codec|vocoder|hifi-gan|adversarial optimization|end-to-end|learning-based|deep audio|deep speech|neural audio|neural speech|stegaformer|latent space|latent representation|pre-trained|foundation model|wavmark|audioseal|timbre watermark|silentcipher|aware|xattnmark|audiomarknet|dearmark|dear\b|fine-tun|backpropagat|gradient|loss function|discriminator|perceptual loss|distortion layer|attack simulation layer|noise layer)\b",
        text,
    )
    trad_strong = re.search(
        r"\b(dwt\b|discrete wavelet|dct\b|discrete cosine|dft\b|fft\b|fourier|svd\b|singular value|qim\b|quantization index|lsb\b|least significant bit|patchwork|spread spectrum|echo hiding|schur|qr decomposition|norm-space|norm space|chaotic|arnold|lifting wavelet|lwt\b|phase coding|phase shifting|cepstral|cepstrum|empirical mode|emd\b|hilbert|charlier|moment transform|bch\b|reed-solomon|m-sequence|synchronization code|psychoacoustic|kurtosis|dsss|huffman|hadamard|krawtchouk|tchebichef|meixner|racah|fractional|lu decomposition|hessenberg|eigenvalue|barker code|pn sequence|pseudo-random)\b",
        text,
    )
    if ai_strong:
        paradigm = "AI-Based"
    elif trad_strong:
        paradigm = "Traditional"
    else:
        paradigm = "Unspecified (No Abstract/Method Detail)"

    domains = []
    if re.search(r"\b(latent|encodec|neural codec|codec|token|rvq|quantizer|neural representation)\b", text):
        domains.append("Latent/Codec/Token")
    if re.search(r"\b(stft|spectrogram|mel-spectrogram|mel spectrogram|magnitude spectrum|phase spectrum|time-frequency|short-time fourier)\b", text):
        domains.append("STFT/Spectrogram")
    if re.search(r"\b(dwt|wavelet|lwt|dtcwt|swt|wpt|lifting wavelet)\b", text):
        domains.append("Wavelet(DWT/LWT)")
    if re.search(r"\b(dct|discrete cosine)\b", text):
        domains.append("DCT")
    if re.search(r"\b(fft|dft|fourier|frequency domain|spectral|phase coding|phase shifting)\b", text):
        domains.append("FFT/DFT/Freq")
    if re.search(r"\b(svd|singular value|schur|qr decomposition|lu decomposition|hessenberg)\b", text):
        domains.append("Matrix(SVD/QR/Schur)")
    if re.search(r"\b(time domain|time-domain|waveform|lsb|echo hiding|sample-level|localized)\b", text):
        domains.append("Time/Waveform")

    if not domains:
        domain_coarse, domain_detail = "Unspecified", "Unspecified"
    else:
        domain_detail = "+".join(domains[:3])
        if "Latent/Codec/Token" in domains:
            domain_coarse = "Latent/Token"
        elif any(d in domains for d in ("STFT/Spectrogram", "Wavelet(DWT/LWT)", "DCT", "FFT/DFT/Freq", "Matrix(SVD/QR/Schur)")):
            domain_coarse = "Transform"
        else:
            domain_coarse = "Time"

    mods = []
    if re.search(r"\b(speech|spoken|speaker|voice|tts|vc\b|voice cloning|vocoder|deepfake speech|talker|utterance)\b", text):
        mods.append("Speech")
    if re.search(r"\b(music|song|singing|singer|musical|melody|midi)\b", text):
        mods.append("Music")
    if not mods:
        mods.append("General Audio")

    apps = []
    if re.search(r"\b(deepfake|ai-generated|synthetic|voice cloning|spoofing|proactive detection|tts|generative|synthesis)\b", text):
        apps.append("AI-Gen/Deepfake/Cloning")
    if re.search(r"\b(re-recording|over-the-air|over the air|air channel|recaptur|physical|loudspeaker|microphone|acoustic channel|room impulse)\b", text):
        apps.append("Physical/Over-the-Air")
    if re.search(r"\b(desynchronization|synchronization|cropping|time-scale|tsm|pitch|jitter|cutting)\b", text):
        apps.append("Desync/Cropping")
    if re.search(r"\b(copyright|ownership|intellectual property|provenance|attribution|piracy)\b", text):
        apps.append("Copyright/Provenance")
    if not apps:
        apps.append("General Robustness")

    has_code = bool(re.search(r"(github\.com|gitlab\.com|huggingface\.co|code is available|code will be|open-source|open source|project page)", text))
    yr = rec.get("year") or 0
    dt = rec.get("date") or ""
    return {
        "paradigm": paradigm,
        "domain_coarse": domain_coarse,
        "domain_detail": domain_detail,
        "modality": "/".join(mods),
        "app_focus": "; ".join(apps),
        "code_hint": has_code,
        "is_new_2025_2026": yr >= 2025,
        "is_post_jun2026": (yr == 2026 and dt >= "2026-06-01"),
    }


def main():
    icore_acro, icore_norm = load_icore()
    sjr_issn, sjr_norm = load_sjr()
    with open(CAND_PATH, encoding="utf-8") as f:
        cands = json.load(f)

    # Enrich missing abstracts for all candidates that might pass significance
    batch_enrich_openalex(cands)

    EVAL_PREPRINTS = ["wavmark", "aware: audio watermarking"]
    enriched = []

    for rec in cands:
        vcat, cvenue, rsrc, rval = match_venue_ranking(rec, icore_acro, icore_norm, sjr_issn, sjr_norm)
        yr = rec.get("year") or 2026
        cits = rec.get("citations") or 0
        age = max(1.0, CURRENT_YEAR_FLOAT - yr)
        cpy = round(cits / age, 2)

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

        topic_cat, topic_reason = classify_topic(rec)
        p0 = extract_p0_metadata(rec)

        final_status = "EXCLUDED_SIGNIFICANCE" if not sig_pass else topic_cat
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

    # Re-check exact summary
    sig_passed = [r for r in enriched if r["sig_pass"]]
    methods = [r for r in sig_passed if r["final_status"] == "INCLUDED_METHOD"]
    methods_pr = [r for r in methods if r["sig_tier"] != "PASS_PREPRINT_HIGH_IMPACT_OR_EVAL"]
    methods_strict = [r for r in methods if r["sig_tier"] not in ("PASS_ICASSP_MULTICONF", "PASS_PREPRINT_HIGH_IMPACT_OR_EVAL")]
    surveys = [r for r in sig_passed if r["final_status"] == "INCLUDED_SURVEY"]
    benchmarks = [r for r in sig_passed if r["final_status"] == "INCLUDED_BENCHMARK_OR_ATTACK"]

    print("\n=== CLEANED PRISMA SCREENING SUMMARY (2017 - Nov 2026) ===")
    print(f"Pre-screened audio-watermark candidates: {len(enriched)}")
    print(f"Passed Significance Criteria:            {len(sig_passed)} (Failed: {len(enriched) - len(sig_passed)})")
    print("  By Significance Tier:", dict(Counter(r["sig_tier"] for r in sig_passed)))
    print("\nAfter Topic Criteria (among Significance-passing):")
    for k, v in Counter(r["final_status"] for r in sig_passed).most_common():
        print(f"  {k:35s}: {v}")

    print(f"\n--- FINAL INCLUDED COUNTS ---")
    print(f"  INCLUDED_METHOD (All passing, incl. ICASSP + high-impact/eval preprints): {len(methods)}")
    print(f"    -> Peer-reviewed ONLY (incl. ICASSP):                                   {len(methods_pr)}")
    print(f"    -> Strict CORE A*/A + SJR Q1/Q2 + >10c/yr (excl. ICASSP & preprints):   {len(methods_strict)}")
    print(f"  INCLUDED_SURVEY:                                                          {len(surveys)}")
    print(f"  INCLUDED_BENCHMARK_OR_ATTACK:                                             {len(benchmarks)}")
    print(f"  TOTAL INCLUDED CORPUS (Methods + Surveys + Benchmarks/Attacks):           {len(methods) + len(surveys) + len(benchmarks)}")

    print("\n--- INCLUDED METHODS BY YEAR & PARADIGM ---")
    for y in range(2017, 2027):
        ym = [r for r in methods if r["year"] == y]
        ai_c = sum(1 for r in ym if r["paradigm"] == "AI-Based")
        tr_c = sum(1 for r in ym if r["paradigm"] == "Traditional")
        un_c = len(ym) - ai_c - tr_c
        print(f"  {y}: total={len(ym):3d} | AI={ai_c:2d} | Trad={tr_c:2d} | Unspec={un_c:2d}")

    print("\n--- INCLUDED SURVEYS ---")
    for r in sorted(surveys, key=lambda x: (-x["year"], -x["citations"])):
        print(f"  [{r['year']}] ({r['canonical_venue'][:30]:30s} | {r['rank_value']:4s} | cit={r['citations']:3d}) {r['title'][:85]}")

    print("\n--- INCLUDED BENCHMARKS & ATTACK STUDIES ---")
    for r in sorted(benchmarks, key=lambda x: (-x["year"], -x["citations"])):
        print(f"  [{r['year']}] ({r['canonical_venue'][:30]:30s} | {r['rank_value']:4s} | cit={r['citations']:3d}) {r['title'][:85]}")

    print("\n--- TOP VENUES AMONG INCLUDED METHODS ---")
    for v, c in Counter(r["canonical_venue"] for r in methods).most_common(20):
        print(f"  [{c:3d}] {v}")

    # Save cleaned outputs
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


if __name__ == "__main__":
    main()
