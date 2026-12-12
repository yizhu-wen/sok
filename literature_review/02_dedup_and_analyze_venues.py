#!/usr/bin/env python3
"""
Step 2: Deduplicate multi-source records (merging DOI + normalized title, preferring peer-reviewed venue over arXiv),
apply transparent pre-screening for audio-modality watermarking relevance, and match venues against ICORE 2026.
"""

import csv
import json
import os
import re
from collections import Counter, defaultdict

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE_DIR, "raw", "all_raw_records.json")
ICORE_PATH = os.path.join(BASE_DIR, "reference", "icore2026.csv")
OUT_DIR = os.path.join(BASE_DIR, "processed")
os.makedirs(OUT_DIR, exist_ok=True)


def norm_title(t):
    t = (t or "").lower()
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"[^a-z0-9]+", "", t)
    return t


def norm_doi(d):
    d = (d or "").strip().lower()
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", d)
    return d


def is_repo_venue(vname, vtype):
    vl = (vname or "").lower()
    if vtype == "repository":
        return True
    repo_markers = ["arxiv", "corr", "ssrn", "techrxiv", "research square", "preprint", "zenodo", "figshare", "hal ", "biorxiv", "medrxiv", "osf preprints", "openreview"]
    return any(m in vl for m in repo_markers)


def venue_priority(rec):
    """Higher score = better canonical bibliographic record (prefer peer-reviewed journal/conf over repo/empty)."""
    v = rec.get("venue") or ""
    vt = rec.get("venue_type") or ""
    if not v:
        return 0
    if is_repo_venue(v, vt):
        return 1
    if vt in ("journal", "conference"):
        return 3
    return 2


def load_icore():
    acronyms = {}
    titles = {}
    with open(ICORE_PATH, encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if len(row) < 5:
                continue
            title = row[1].strip()
            acro = row[2].strip()
            rank = row[4].strip()
            if acro:
                acronyms[acro.lower()] = (acro, title, rank)
            if title:
                titles[norm_title(title)] = (acro, title, rank)
    return acronyms, titles


def main():
    with open(RAW_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    print(f"Loaded {len(raw)} raw records.")

    # Filter year 2017..2026
    in_window = []
    out_window = 0
    for r in raw:
        y = r.get("year")
        try:
            y = int(y)
        except Exception:
            y = None
        if y is None or y < 2017 or y > 2026:
            out_window += 1
            continue
        r["year"] = y
        if not (r.get("title") or "").strip():
            continue
        in_window.append(r)
    print(f"In 2017-2026 window with title: {len(in_window)} (excluded out-of-window: {out_window})")

    # Deduplicate: union-find style by normalized DOI and normalized title
    doi_to_cluster = {}
    title_to_cluster = {}
    clusters = []

    for r in in_window:
        d = norm_doi(r.get("doi"))
        # Do not merge distinct papers on generic arXiv DOIs if title differs, only merge if doi matches
        nt = norm_title(r.get("title"))
        if len(nt) < 10:
            continue

        cid = None
        if d and d in doi_to_cluster:
            cid = doi_to_cluster[d]
        elif nt in title_to_cluster:
            cid = title_to_cluster[nt]

        if cid is None:
            cid = len(clusters)
            clusters.append([r])
        else:
            clusters[cid].append(r)

        if d:
            doi_to_cluster[d] = cid
        title_to_cluster[nt] = cid

    print(f"Unique deduplicated works: {len(clusters)}")

    # Merge each cluster into a canonical record
    merged = []
    for idx, recs in enumerate(clusters):
        # Choose best record for venue/metadata
        recs_sorted = sorted(
            recs,
            key=lambda x: (venue_priority(x), 1 if x.get("doi") else 0, len(x.get("abstract") or ""), x.get("citations") or 0),
            reverse=True,
        )
        best = recs_sorted[0]

        # Collect best abstract, max citations, all sources, all search_ids, all venues, peer-reviewed DOI
        best_abs = max((r.get("abstract") or "" for r in recs), key=len)
        max_cit = max((r.get("citations") or 0 for r in recs))
        # Prefer non-arXiv DOI if available
        dois = [norm_doi(r.get("doi")) for r in recs if norm_doi(r.get("doi"))]
        non_arxiv_dois = [d for d in dois if "arxiv" not in d]
        best_doi = non_arxiv_dois[0] if non_arxiv_dois else (dois[0] if dois else "")

        # Prefer peer-reviewed publication year if published venue exists
        pr_recs = [r for r in recs if venue_priority(r) >= 2]
        if pr_recs:
            pr_recs.sort(key=lambda x: (venue_priority(x), x.get("year") or 0), reverse=True)
            canon_venue = pr_recs[0].get("venue") or ""
            canon_vtype = pr_recs[0].get("venue_type") or ""
            canon_year = pr_recs[0].get("year")
            canon_issn = pr_recs[0].get("issn_l") or ""
            canon_issns = pr_recs[0].get("issns") or []
            canon_pub = pr_recs[0].get("publisher") or ""
            canon_dblp_key = ""
            for r in pr_recs:
                if r.get("source_db") == "DBLP" and r.get("id"):
                    canon_dblp_key = r["id"]
                    break
        else:
            canon_venue = best.get("venue") or ""
            canon_vtype = best.get("venue_type") or ""
            canon_year = best.get("year")
            canon_issn = best.get("issn_l") or ""
            canon_issns = best.get("issns") or []
            canon_pub = best.get("publisher") or ""
            canon_dblp_key = best.get("id") if best.get("source_db") == "DBLP" else ""

        # Collect any ISSNs across cluster
        all_issns = set(canon_issns)
        for r in recs:
            if r.get("issn_l"):
                all_issns.add(r["issn_l"])
            for x in (r.get("issns") or []):
                all_issns.add(x)

        best_authors = max((r.get("authors") or [] for r in recs), key=len)
        arxiv_comments = [r.get("arxiv_comment") for r in recs if r.get("arxiv_comment")]

        merged.append({
            "uid": f"W{idx+1:05d}",
            "title": best.get("title") or "",
            "year": canon_year,
            "doi": best_doi,
            "venue": canon_venue,
            "venue_type": canon_vtype,
            "is_preprint_only": is_repo_venue(canon_venue, canon_vtype) or (canon_venue == ""),
            "arxiv_comment": " | ".join(sorted(set(arxiv_comments))),
            "issn_l": canon_issn,
            "issns": sorted(all_issns),
            "publisher": canon_pub,
            "dblp_key": canon_dblp_key,
            "citations": max_cit,
            "authors": best_authors,
            "abstract": best_abs,
            "sources": sorted(set(r["source_db"] for r in recs)),
            "search_ids": sorted(set(r["search_id"] for r in recs)),
            "all_venues_seen": sorted(set(r.get("venue") or "" for r in recs if r.get("venue"))),
        })

    # Pre-screen for audio-modality + watermarking relevance
    # (Broad queries like OA-11 or DBLP-07 pull LLM text/image watermarking papers from S&P/CCS/NeurIPS)
    AUDIO_TITLE_RE = re.compile(
        r"\b(audio|speech|voice|music|musical|acoustic|singing|singer|song|sound|spoken|speaker|vocoder|timbre|tts|text-to-speech|deepfake speech|spoken|asr|podcast|waveform|spectrogram)\b",
        re.I,
    )
    WM_RE = re.compile(r"watermark", re.I)
    NON_AUDIO_TITLE_RE = re.compile(
        r"\b(image watermarking|video watermarking|text watermarking|llm watermarking|large language model|3d mesh|point cloud|database watermarking|graph watermarking|tabular|medical image|remote sensing|software watermarking|code watermarking|rag watermarking|ecg |eeg |dna |protein|radiograph|xray|ct scan|mri )\b",
        re.I,
    )
    SURVEY_RE = re.compile(r"\b(survey|review|overview|systematic|state of the art|state-of-the-art|taxonomy|sok)\b", re.I)

    AUDIO_VENUE_RE = re.compile(
        r"(transactions on audio|interspeech|icassp|acoustics,? speech|speech communication|computer speech|audio engineering society|acoustical society)",
        re.I,
    )

    relevant = []
    off_topic = []
    for rec in merged:
        t = rec["title"]
        ab = rec["abstract"]
        v = rec["venue"] or ""
        has_wm_title = bool(WM_RE.search(t))
        has_wm_abs = bool(WM_RE.search(ab))
        has_audio_title = bool(AUDIO_TITLE_RE.search(t))
        has_audio_abs = bool(AUDIO_TITLE_RE.search(ab))
        is_audio_venue = bool(AUDIO_VENUE_RE.search(v))
        is_survey_mm = bool(SURVEY_RE.search(t) and re.search(r"\b(multimedia|artificial intelligence|ai-generated|generative ai|deep learning)\b", t, re.I) and has_wm_title)

        if not (has_wm_title or has_wm_abs):
            rec["pre_screen"] = "EXCLUDED_NO_WATERMARK"
            off_topic.append(rec)
            continue

        if has_audio_title and (has_wm_title or has_wm_abs):
            rec["pre_screen"] = "CANDIDATE_AUDIO_TITLE"
            relevant.append(rec)
        elif is_audio_venue and has_wm_title and not NON_AUDIO_TITLE_RE.search(t):
            rec["pre_screen"] = "CANDIDATE_AUDIO_VENUE"
            relevant.append(rec)
        elif is_survey_mm:
            rec["pre_screen"] = "CANDIDATE_MULTIMEDIA_SURVEY"
            relevant.append(rec)
        elif has_wm_title and has_audio_abs and not NON_AUDIO_TITLE_RE.search(t):
            # Check if audio/speech/voice/music appears prominently in abstract
            if re.search(r"(audio|speech|voice|music|acoustic|timbre|vocoder|deepfake).{0,35}watermark|watermark.{0,35}(audio|speech|voice|music|acoustic|timbre|vocoder)", ab, re.I):
                rec["pre_screen"] = "CANDIDATE_AUDIO_ABSTRACT"
                relevant.append(rec)
            else:
                rec["pre_screen"] = "EXCLUDED_NON_AUDIO_PRIMARY"
                off_topic.append(rec)
        else:
            rec["pre_screen"] = "EXCLUDED_NON_AUDIO_PRIMARY"
            off_topic.append(rec)

    print(f"Pre-screened audio-watermark candidates: {len(relevant)} (off-topic excluded: {len(off_topic)})")
    print("  Breakdown of candidates:", Counter(r["pre_screen"] for r in relevant))
    print("  Preprint-only vs Published among candidates:", Counter(r["is_preprint_only"] for r in relevant))

    # Print top venues among published candidates
    pub_cands = [r for r in relevant if not r["is_preprint_only"]]
    v_counts = Counter((r["venue"], r["venue_type"]) for r in pub_cands)
    print(f"\nDistinct published venues among {len(pub_cands)} published candidates: {len(v_counts)}")
    print("Top 50 published venues:")
    for (v, vt), c in v_counts.most_common(50):
        print(f"  [{c:3d}] ({vt or '?':10s}) {v}")

    with open(os.path.join(OUT_DIR, "dedup_all.json"), "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT_DIR, "candidates_prescreened.json"), "w", encoding="utf-8") as f:
        json.dump(relevant, f, ensure_ascii=False, indent=1)
    with open(os.path.join(OUT_DIR, "excluded_prescreen.json"), "w", encoding="utf-8") as f:
        json.dump(off_topic, f, ensure_ascii=False, indent=1)

    # Save unique venues list for ranking verification
    venue_rows = []
    venue_issns = defaultdict(set)
    venue_pubs = defaultdict(set)
    venue_dblp = defaultdict(set)
    for r in pub_cands:
        key = (r["venue"], r["venue_type"])
        for issn in r["issns"]:
            venue_issns[key].add(issn)
        if r["publisher"]:
            venue_pubs[key].add(r["publisher"])
        if r["dblp_key"]:
            parts = r["dblp_key"].split("/")
            if len(parts) >= 2:
                venue_dblp[key].add("/".join(parts[:2]))
    for (v, vt), c in v_counts.most_common():
        venue_rows.append({
            "venue": v,
            "venue_type": vt,
            "paper_count": c,
            "issns": ";".join(sorted(venue_issns[(v, vt)])),
            "publishers": ";".join(sorted(venue_pubs[(v, vt)])),
            "dblp_prefix": ";".join(sorted(venue_dblp[(v, vt)])),
        })
    with open(os.path.join(OUT_DIR, "candidate_venues.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["venue", "venue_type", "paper_count", "issns", "publishers", "dblp_prefix"])
        w.writeheader()
        w.writerows(venue_rows)
    print(f"\nSaved {len(venue_rows)} unique venues to processed/candidate_venues.csv")


if __name__ == "__main__":
    main()
