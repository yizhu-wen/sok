#!/usr/bin/env python3
"""
Step 5a: Enrich missing abstracts for all 229 included methods using:
  1. OpenAlex exact title search (catches Crossref records whose DOI differed or wasn't matched)
  2. Crossref single-DOI metadata lookup (some publishers include XML abstracts on single-DOI GET)
  3. arXiv title search (catches 2023-2026 ML/speech papers that also have an arXiv preprint with abstract)
Prints full diagnostic of all 229 methods (including venues, duplicates, and remaining unspecified ones).
"""

import csv
import json
import os
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
SCREENED_JSON = os.path.join(BASE_DIR, "processed", "all_candidates_ranked_screened.json")
ENRICHED_METHODS_JSON = os.path.join(BASE_DIR, "processed", "methods_229_enriched.json")
USER_AGENT = "AudioWatermarkingSoK/2.0 (mailto:research-sok@example.edu)"


def norm_t(t):
    return re.sub(r"[^a-z0-9]+", "", (t or "").lower())


def reconstruct_abstract(inv_idx):
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    pos_map = {}
    for w, ps in inv_idx.items():
        for p in ps:
            pos_map[p] = w
    return " ".join(pos_map[k] for k in sorted(pos_map.keys())) if pos_map else ""


def strip_xml(s):
    return " ".join(re.sub(r"<[^>]+>", " ", s or "").split())


def fetch_json(url):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None


def enrich_one(rec):
    title = rec.get("title") or ""
    nt = norm_t(title)
    doi = (rec.get("doi") or "").strip()
    ab = rec.get("abstract") or ""

    # 1. Try OpenAlex title search if abstract missing/short
    if len(ab) < 80:
        q = urllib.parse.quote(title[:120])
        data = fetch_json(f"https://api.openalex.org/works?search={q}&per-page=3&select=doi,title,cited_by_count,abstract_inverted_index")
        if data:
            for w in data.get("results", []):
                wt = norm_t(w.get("title") or "")
                if wt and (wt == nt or wt[:35] == nt[:35] or nt in wt or wt in nt):
                    cand_ab = reconstruct_abstract(w.get("abstract_inverted_index"))
                    if len(cand_ab) > len(ab):
                        ab = cand_ab
                        rec["abstract"] = ab
                        rec["abstract_source"] = "OpenAlex_TitleSearch"
                    if (w.get("cited_by_count") or 0) > (rec.get("citations") or 0):
                        rec["citations"] = w["cited_by_count"]
                    break
        time.sleep(0.15)

    # 2. Try Crossref single DOI lookup if still missing abstract
    if len(ab) < 80 and doi:
        data = fetch_json(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}")
        if data and "message" in data:
            cand_ab = strip_xml(data["message"].get("abstract") or "")
            if len(cand_ab) > len(ab):
                ab = cand_ab
                rec["abstract"] = ab
                rec["abstract_source"] = "Crossref_DOI"
        time.sleep(0.12)

    # 3. Try arXiv title search for 2021-2026 papers if still missing abstract
    if len(ab) < 80 and (rec.get("year") or 0) >= 2021:
        clean_words = " ".join(re.findall(r"[A-Za-z0-9]+", title)[:8])
        params = urllib.parse.urlencode({"search_query": f'ti:"{clean_words}"', "max_results": 2})
        try:
            req = urllib.request.Request(f"http://export.arxiv.org/api/query?{params}", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=15) as resp:
                root = ET.fromstring(resp.read())
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("atom:entry", ns):
                at = norm_t(entry.findtext("atom:title", "", ns))
                if at and (at[:30] == nt[:30] or nt[:30] in at):
                    cand_ab = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
                    if len(cand_ab) > len(ab):
                        ab = cand_ab
                        rec["abstract"] = ab
                        rec["abstract_source"] = "arXiv_TitleSearch"
                    break
        except Exception:
            pass
        time.sleep(0.25)

    return len(ab) >= 80


def main():
    with open(SCREENED_JSON, encoding="utf-8") as f:
        all_cands = json.load(f)

    methods = [r for r in all_cands if r["final_status"] == "INCLUDED_METHOD"]
    before_no_abs = sum(1 for r in methods if len(r.get("abstract") or "") < 80)
    print(f"Total INCLUDED_METHOD: {len(methods)}, missing/short abstract before: {before_no_abs}")

    newly_enriched = 0
    for idx, r in enumerate(methods):
        if len(r.get("abstract") or "") < 80:
            ok = enrich_one(r)
            if ok:
                newly_enriched += 1
        if (idx + 1) % 50 == 0:
            print(f"  Processed {idx+1}/{len(methods)} (newly enriched so far: {newly_enriched})")

    after_no_abs = sum(1 for r in methods if len(r.get("abstract") or "") < 80)
    print(f"Done! Newly enriched: {newly_enriched}. Missing/short abstract after: {after_no_abs}")

    with open(ENRICHED_METHODS_JSON, "w", encoding="utf-8") as f:
        json.dump(methods, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
