#!/usr/bin/env python3
"""
Step 1: Multi-source reproducible literature search for Audio Watermarking SoK (2017 - Nov 2026).
Follows and extends Section 2.2 & Appendix C of the AsiaCCS 2027 SoK manuscript.
Sources:
  1. OpenAlex API (covers IEEE Xplore, ACM DL, Springer, Elsevier, ISCA, PMLR, NeurIPS, USENIX, NDSS, arXiv, etc.)
  2. Crossref API (publisher DOI registry: IEEE, ACM, Springer, Elsevier, Wiley, ISCA, MDPI, etc.)
  3. DBLP API (authoritative CS conference & journal bibliography, including top-4 security + ML + speech + multimedia)
Logs exact source, query, date, returned total, and fetched count to logs/search_log.csv.
"""

import csv
import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "raw")
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

USER_AGENT = "AudioWatermarkingSoK/2.0 (mailto:research-sok@example.edu)"
RUN_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")

search_log = []


def fetch_json(url, retries=3, sleep_base=1.0):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8", errors="ignore"))
        except Exception as e:
            if attempt == retries - 1:
                print(f"  [ERROR] {url[:120]} -> {e}")
                return None
            time.sleep(sleep_base * (attempt + 1))
    return None


def reconstruct_abstract(inv_idx):
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    pos_map = {}
    for word, positions in inv_idx.items():
        for p in positions:
            pos_map[p] = word
    if not pos_map:
        return ""
    return " ".join(pos_map[k] for k in sorted(pos_map.keys()))


def query_openalex(search_id, label, filter_str, max_pages=15, per_page=200):
    """Fetch paginated results from OpenAlex using page=1..N (complete recall without cursor auth)."""
    results = []
    total_count = 0
    for page in range(1, max_pages + 1):
        params = urllib.parse.urlencode({
            "filter": filter_str,
            "per-page": per_page,
            "page": page,
            "select": "id,doi,title,publication_year,publication_date,type,cited_by_count,primary_location,locations,authorships,abstract_inverted_index,open_access,biblio"
        })
        url = f"https://api.openalex.org/works?{params}"
        data = fetch_json(url)
        if not data:
            break
        if page == 1:
            total_count = data.get("meta", {}).get("count", 0)
        batch = data.get("results", [])
        if not batch:
            break
        for w in batch:
            loc = w.get("primary_location") or {}
            src = loc.get("source") or {}
            # Also scan all locations for a peer-reviewed venue if primary is repository/arXiv
            best_venue = src.get("display_name") or ""
            best_issn = src.get("issn_l") or ""
            best_issns = src.get("issn") or []
            best_src_type = src.get("type") or ""
            best_publisher = src.get("host_organization_name") or ""
            all_venues = []
            for l in (w.get("locations") or []):
                s = (l or {}).get("source") or {}
                vname = s.get("display_name") or ""
                vtype = s.get("type") or ""
                if vname:
                    all_venues.append({"name": vname, "type": vtype, "issn_l": s.get("issn_l") or "", "issn": s.get("issn") or []})
                if best_src_type in ("", "repository") and vtype in ("journal", "conference"):
                    best_venue = vname
                    best_issn = s.get("issn_l") or ""
                    best_issns = s.get("issn") or []
                    best_src_type = vtype
                    best_publisher = s.get("host_organization_name") or ""

            authors = []
            for a in (w.get("authorships") or [])[:15]:
                dn = (a.get("author") or {}).get("display_name")
                if dn:
                    authors.append(dn)

            results.append({
                "source_db": "OpenAlex",
                "search_id": search_id,
                "query_label": label,
                "id": w.get("id") or "",
                "doi": (w.get("doi") or "").replace("https://doi.org/", "").strip().lower(),
                "title": (w.get("title") or "").strip(),
                "year": w.get("publication_year"),
                "date": w.get("publication_date") or "",
                "work_type": w.get("type") or "",
                "venue": best_venue,
                "venue_type": best_src_type,
                "issn_l": best_issn,
                "issns": best_issns,
                "publisher": best_publisher,
                "all_venues": all_venues,
                "citations": w.get("cited_by_count") or 0,
                "authors": authors,
                "abstract": reconstruct_abstract(w.get("abstract_inverted_index")),
            })
        if len(results) >= total_count or len(batch) < per_page:
            break
        time.sleep(0.15)

    print(f"[OpenAlex] {search_id} ({label}): total={total_count}, fetched={len(results)}")
    search_log.append({
        "search_id": search_id,
        "date": RUN_DATE,
        "source": "OpenAlex",
        "query_label": label,
        "query": filter_str,
        "returned_count": total_count,
        "fetched_count": len(results),
    })
    return results


def query_crossref(search_id, label, query_title, rows=200, max_pages=5):
    """Fetch results from Crossref using query.title + date filter 2017-2026."""
    results = []
    total_count = 0
    for page in range(max_pages):
        offset = page * rows
        params = urllib.parse.urlencode({
            "query.title": query_title,
            "filter": "from-pub-date:2017-01-01,until-pub-date:2026-12-31",
            "rows": rows,
            "offset": offset,
            "select": "DOI,title,container-title,published,issued,type,is-referenced-by-count,ISSN,publisher,author,abstract"
        })
        url = f"https://api.crossref.org/works?{params}"
        data = fetch_json(url)
        if not data or "message" not in data:
            break
        msg = data["message"]
        if page == 0:
            total_count = msg.get("total-results", 0)
        items = msg.get("items", [])
        if not items:
            break
        for it in items:
            titles = it.get("title") or []
            title = titles[0].strip() if titles else ""
            # Crossref query.title is soft-ranked; keep items that actually contain watermark/audio-related stem
            tl = title.lower()
            if "watermark" not in tl:
                continue
            ct = it.get("container-title") or []
            venue = ct[0].strip() if ct else ""
            issued = (it.get("issued") or {}).get("date-parts", [[None]])[0]
            yr = issued[0] if issued else None
            authors = []
            for a in (it.get("author") or [])[:15]:
                nm = " ".join(x for x in [a.get("given", ""), a.get("family", "")] if x).strip()
                if nm:
                    authors.append(nm)
            results.append({
                "source_db": "Crossref",
                "search_id": search_id,
                "query_label": label,
                "id": it.get("DOI") or "",
                "doi": (it.get("DOI") or "").strip().lower(),
                "title": title,
                "year": yr,
                "date": "-".join(str(x) for x in issued if x) if issued and issued[0] else "",
                "work_type": it.get("type") or "",
                "venue": venue,
                "venue_type": "conference" if "proceedings" in (it.get("type") or "") else ("journal" if "journal" in (it.get("type") or "") else ""),
                "issn_l": (it.get("ISSN") or [""])[0],
                "issns": it.get("ISSN") or [],
                "publisher": it.get("publisher") or "",
                "all_venues": [{"name": venue, "type": it.get("type") or ""}] if venue else [],
                "citations": it.get("is-referenced-by-count") or 0,
                "authors": authors,
                "abstract": (it.get("abstract") or "").strip(),
            })
        if offset + rows >= min(total_count, rows * max_pages):
            break
        time.sleep(0.2)

    print(f"[Crossref] {search_id} ({label}): total={total_count}, kept_watermark_in_title={len(results)}")
    search_log.append({
        "search_id": search_id,
        "date": RUN_DATE,
        "source": "Crossref",
        "query_label": label,
        "query": f"query.title={query_title} [2017-2026]",
        "returned_count": total_count,
        "fetched_count": len(results),
    })
    return results


def query_dblp(search_id, label, q_str, max_hits=1000):
    """Fetch results from DBLP publication search API."""
    results = []
    params = urllib.parse.urlencode({
        "q": q_str,
        "format": "json",
        "h": max_hits,
    })
    url = f"https://dblp.org/search/publ/api?{params}"
    data = fetch_json(url)
    total_count = 0
    if data and "result" in data:
        hits_obj = data["result"].get("hits", {})
        total_count = int(hits_obj.get("@total", 0))
        for h in hits_obj.get("hit", []):
            info = h.get("info", {})
            yr_s = info.get("year")
            try:
                yr = int(yr_s)
            except Exception:
                yr = None
            if yr is None or yr < 2017 or yr > 2026:
                continue
            authors_raw = (info.get("authors") or {}).get("author", [])
            if isinstance(authors_raw, dict):
                authors_raw = [authors_raw]
            elif isinstance(authors_raw, str):
                authors_raw = [{"text": authors_raw}]
            authors = [a.get("text", "") if isinstance(a, dict) else str(a) for a in authors_raw]
            doi = (info.get("doi") or "").strip().lower()
            venue = info.get("venue") or ""
            if isinstance(venue, list):
                venue = " ".join(venue)
            vtype = (info.get("type") or "").lower()
            results.append({
                "source_db": "DBLP",
                "search_id": search_id,
                "query_label": label,
                "id": info.get("key") or "",
                "doi": doi,
                "title": (info.get("title") or "").rstrip(".").strip(),
                "year": yr,
                "date": str(yr),
                "work_type": info.get("type") or "",
                "venue": venue,
                "venue_type": "conference" if "conference" in vtype else ("journal" if "journal" in vtype else "repository" if "informal" in vtype else ""),
                "issn_l": "",
                "issns": [],
                "publisher": "",
                "all_venues": [{"name": venue, "type": vtype, "dblp_key": info.get("key") or ""}] if venue else [],
                "citations": 0,
                "authors": authors,
                "abstract": "",
            })
    print(f"[DBLP] {search_id} ({label}): total_all_years={total_count}, kept_2017_2026={len(results)}")
    search_log.append({
        "search_id": search_id,
        "date": RUN_DATE,
        "source": "DBLP",
        "query_label": label,
        "query": q_str,
        "returned_count": total_count,
        "fetched_count": len(results),
    })
    time.sleep(0.4)
    return results


def main():
    all_records = []

    print("=== 1. OpenAlex Queries (Appendix C phrases + broad title/abstract) ===")
    oa_queries = [
        # Exact carrier-level phrases in title (high precision)
        ("OA-01", "title: audio watermarking", 'title.search:"audio watermarking",publication_year:2017-2026'),
        ("OA-02", "title: speech watermarking", 'title.search:"speech watermarking",publication_year:2017-2026'),
        ("OA-03", "title: voice watermarking", 'title.search:"voice watermarking",publication_year:2017-2026'),
        ("OA-04", "title: music watermarking", 'title.search:"music watermarking",publication_year:2017-2026'),
        ("OA-05", "title: acoustic watermarking", 'title.search:"acoustic watermarking",publication_year:2017-2026'),
        ("OA-06", "title: audio watermark", 'title.search:"audio watermark",publication_year:2017-2026'),
        ("OA-07", "title: speech watermark", 'title.search:"speech watermark",publication_year:2017-2026'),
        ("OA-08", "title: voice watermark", 'title.search:"voice watermark",publication_year:2017-2026'),
        ("OA-09", "title: music watermark", 'title.search:"music watermark",publication_year:2017-2026'),
        # Non-adjacent carrier + watermark in title (catches "Timbre Watermarking", "Watermarking for Audio Generation", "Watermarking of Speech", etc.)
        ("OA-10", "title: (audio|speech|voice|music|acoustic|timbre|vocoder|tts) AND (watermark|watermarking)",
         'title.search:(audio OR speech OR voice OR music OR acoustic OR timbre OR vocoder OR speaker OR singing) AND (watermark OR watermarking),publication_year:2017-2026'),
        # Secondary & recent queries (broad boolean to maximize recall)
        ("OA-11", "title_abs: neural/generative/deep audio/speech watermarking",
         'title_and_abstract.search:(neural OR generative OR "deep learning" OR "voice cloning" OR deepfake) AND (audio OR speech OR voice) AND (watermark OR watermarking),publication_year:2017-2026'),
        ("OA-12", "title_abs: re-recording/over-the-air audio watermarking",
         'title_and_abstract.search:("re-recording" OR "over-the-air" OR recapturing OR "acoustic channel") AND (audio OR speech) AND (watermark OR watermarking),publication_year:2017-2026'),
        ("OA-13", "title_abs: audio watermark attack/benchmark/removal",
         'title.search:(attack OR removal OR benchmark OR robustness OR proactive OR localized) AND (audio OR speech OR voice OR "ai-generated") AND (watermark OR watermarking),publication_year:2017-2026'),
        # Boundary terms explicitly logged per Appendix C
        ("OA-14", "boundary: fragile/zero audio watermarking",
         'title.search:(fragile OR "zero-watermarking" OR "zero watermarking") AND (audio OR speech OR voice OR music),publication_year:2017-2026'),
        # Broad multimedia watermarking surveys (catches NDSS-suggested surveys)
        ("OA-15", "surveys: multimedia/AI watermarking surveys",
         'title.search:(survey OR review) AND (watermarking OR watermark) AND (audio OR multimedia OR speech OR "artificial intelligence"),publication_year:2017-2026'),
    ]
    for sid, label, fstr in oa_queries:
        all_records.extend(query_openalex(sid, label, fstr, max_pages=15, per_page=200))

    print("\n=== 2. Crossref Queries (Publisher DOI verification, 2017-2026) ===")
    cr_queries = [
        ("CR-01", "title: audio watermarking", '"audio watermarking"'),
        ("CR-02", "title: speech watermarking", '"speech watermarking"'),
        ("CR-03", "title: voice watermarking", '"voice watermarking"'),
        ("CR-04", "title: music watermarking", '"music watermarking"'),
        ("CR-05", "title: acoustic watermarking", '"acoustic watermarking"'),
        ("CR-06", "title: audio watermark", '"audio watermark"'),
        ("CR-07", "title: speech watermark", '"speech watermark"'),
    ]
    for sid, label, q in cr_queries:
        all_records.extend(query_crossref(sid, label, q, rows=200, max_pages=4))

    print("\n=== 3. DBLP Queries (CS Security, ML, Speech, Multimedia venues) ===")
    dblp_queries = [
        ("DBLP-01", "audio watermark*", "audio watermark"),
        ("DBLP-02", "speech watermark*", "speech watermark"),
        ("DBLP-03", "voice watermark*", "voice watermark"),
        ("DBLP-04", "music watermark*", "music watermark"),
        ("DBLP-05", "acoustic watermark*", "acoustic watermark"),
        ("DBLP-06", "timbre watermark*", "timbre watermark"),
        # Year-by-year / venue-specific checks for top-4 security + AsiaCCS + ML + Speech
        ("DBLP-07", "Top Security venues: watermark*", "watermark venue:SP:|venue:USENIX|venue:NDSS|venue:CCS|venue:AsiaCCS"),
        ("DBLP-08", "Top Security Journals (TIFS/TDSC): audio/speech/voice/music watermark*", "watermark audio|speech|voice|music venue:TIFS|venue:TDSC"),
        ("DBLP-09", "Top ML venues (ICML/NeurIPS/ICLR/AAAI/IJCAI): audio/speech/voice/music watermark*", "watermark audio|speech|voice|music venue:ICML|venue:NeurIPS|venue:NIPS|venue:ICLR|venue:AAAI|venue:IJCAI"),
        ("DBLP-10", "Top Speech venues (ICASSP/Interspeech/TASLP): watermark*", "watermark venue:ICASSP|venue:INTERSPEECH|venue:Interspeech|venue:TASLP"),
        ("DBLP-11", "Top Multimedia venues (ACM MM/ICME/TMM/TOMM): audio/speech/music watermark*", "watermark audio|speech|voice|music venue:MM|venue:ICME|venue:TMM|venue:TOMM"),
    ]
    for sid, label, q in dblp_queries:
        all_records.extend(query_dblp(sid, label, q, max_hits=1000))

    raw_path = os.path.join(RAW_DIR, "all_raw_records.json")
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False, indent=1)

    log_path = os.path.join(LOG_DIR, "search_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["search_id", "date", "source", "query_label", "query", "returned_count", "fetched_count"])
        writer.writeheader()
        writer.writerows(search_log)

    print(f"\nDONE. Total raw records fetched: {len(all_records)}")
    print(f"Saved raw records to: {raw_path}")
    print(f"Saved search log to:  {log_path}")


if __name__ == "__main__":
    main()
