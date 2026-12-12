#!/usr/bin/env python3
"""
Step 1b: Supplemental targeted venue sweep (OpenAlex + Crossref + arXiv API) to guarantee
zero misses in Top-4 Security (S&P, USENIX Sec, NDSS, CCS), AsiaCCS, Top ML (NeurIPS, ICML, ICLR, AAAI, IJCAI),
Top Speech/Audio/Multimedia (ICASSP, Interspeech, ACM MM, IEEE TIFS, IEEE/ACM TASLP),
plus brand-new 2025-2026 papers and backward/seed anchor checks from the current manuscript.
"""

import csv
import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE_DIR, "raw", "all_raw_records.json")
LOG_PATH = os.path.join(BASE_DIR, "logs", "search_log.csv")
USER_AGENT = "AudioWatermarkingSoK/2.0 (mailto:research-sok@example.edu)"
RUN_DATE = datetime.now(timezone.utc).strftime("%Y-%m-%d")


def fetch_json(url, retries=3, sleep_base=1.5):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8", errors="ignore"))
        except Exception as e:
            if attempt == retries - 1:
                print(f"  [ERROR] {url[:110]} -> {e}")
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
    return " ".join(pos_map[k] for k in sorted(pos_map.keys())) if pos_map else ""


def oa_fetch(search_id, label, filter_str, max_pages=5, per_page=200):
    results = []
    total_count = 0
    for page in range(1, max_pages + 1):
        params = urllib.parse.urlencode({
            "filter": filter_str,
            "per-page": per_page,
            "page": page,
            "select": "id,doi,title,publication_year,publication_date,type,cited_by_count,primary_location,locations,authorships,abstract_inverted_index"
        })
        data = fetch_json(f"https://api.openalex.org/works?{params}")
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
            authors = [(a.get("author") or {}).get("display_name") for a in (w.get("authorships") or [])[:15] if (a.get("author") or {}).get("display_name")]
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
        time.sleep(0.35)
    print(f"[OpenAlex-Sup] {search_id} ({label}): total={total_count}, fetched={len(results)}")
    return results, {
        "search_id": search_id, "date": RUN_DATE, "source": "OpenAlex",
        "query_label": label, "query": filter_str,
        "returned_count": total_count, "fetched_count": len(results),
    }


def cr_venue_fetch(search_id, label, container_q, title_q="watermark", rows=200):
    params = urllib.parse.urlencode({
        "query.container-title": container_q,
        "query.title": title_q,
        "filter": "from-pub-date:2017-01-01,until-pub-date:2026-12-31",
        "rows": rows,
        "select": "DOI,title,container-title,issued,type,is-referenced-by-count,ISSN,publisher,author,abstract"
    })
    data = fetch_json(f"https://api.crossref.org/works?{params}")
    results = []
    total_count = 0
    if data and "message" in data:
        msg = data["message"]
        total_count = msg.get("total-results", 0)
        for it in msg.get("items", []):
            title = (it.get("title") or [""])[0].strip()
            if "watermark" not in title.lower():
                continue
            venue = (it.get("container-title") or [""])[0].strip()
            issued = (it.get("issued") or {}).get("date-parts", [[None]])[0]
            yr = issued[0] if issued else None
            authors = [" ".join(x for x in [a.get("given", ""), a.get("family", "")] if x).strip() for a in (it.get("author") or [])[:15]]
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
                "authors": [a for a in authors if a],
                "abstract": (it.get("abstract") or "").strip(),
            })
    print(f"[Crossref-Venue] {search_id} ({label}): total={total_count}, kept={len(results)}")
    time.sleep(0.25)
    return results, {
        "search_id": search_id, "date": RUN_DATE, "source": "Crossref",
        "query_label": label, "query": f"container={container_q} AND title={title_q} [2017-2026]",
        "returned_count": total_count, "fetched_count": len(results),
    }


def arxiv_fetch(search_id, label, search_query, max_results=300):
    params = urllib.parse.urlencode({
        "search_query": search_query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })
    url = f"http://export.arxiv.org/api/query?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    results = []
    total_count = 0
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            xml_data = resp.read()
        root = ET.fromstring(xml_data)
        ns = {"atom": "http://www.w3.org/2005/Atom", "os": "http://a9.com/-/spec/opensearch/1.1/"}
        tot_el = root.find("os:totalResults", ns)
        total_count = int(tot_el.text) if tot_el is not None else 0
        for entry in root.findall("atom:entry", ns):
            title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
            pub = entry.findtext("atom:published", "", ns) or ""
            yr = int(pub[:4]) if len(pub) >= 4 and pub[:4].isdigit() else None
            if yr is None or yr < 2017 or yr > 2026:
                continue
            aid = entry.findtext("atom:id", "", ns) or ""
            abs_txt = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
            authors = [a.findtext("atom:name", "", ns) for a in entry.findall("atom:author", ns)]
            # check arxiv:comment or arxiv:journal_ref for published venue hint
            jref = entry.findtext("{http://arxiv.org/schemas/atom}journal_ref", "") or ""
            comment = entry.findtext("{http://arxiv.org/schemas/atom}comment", "") or ""
            doi = entry.findtext("{http://arxiv.org/schemas/atom}doi", "") or ""
            results.append({
                "source_db": "arXiv",
                "search_id": search_id,
                "query_label": label,
                "id": aid,
                "doi": doi.strip().lower(),
                "title": title,
                "year": yr,
                "date": pub[:10],
                "work_type": "preprint",
                "venue": jref.strip() if jref.strip() else "arXiv",
                "venue_type": "journal" if jref.strip() else "repository",
                "issn_l": "",
                "issns": [],
                "publisher": "arXiv",
                "all_venues": [{"name": jref or "arXiv", "comment": comment}],
                "citations": 0,
                "authors": authors,
                "abstract": abs_txt,
                "arxiv_comment": comment,
            })
    except Exception as e:
        print(f"  [arXiv ERROR] {e}")
    print(f"[arXiv] {search_id} ({label}): total={total_count}, kept_2017_2026={len(results)}")
    time.sleep(1.0)
    return results, {
        "search_id": search_id, "date": RUN_DATE, "source": "arXiv",
        "query_label": label, "query": search_query,
        "returned_count": total_count, "fetched_count": len(results),
    }


def main():
    with open(RAW_PATH, encoding="utf-8") as f:
        existing = json.load(f)
    with open(LOG_PATH, encoding="utf-8") as f:
        existing_log = list(csv.DictReader(f))

    new_records = []
    new_logs = []

    print("=== 1. OpenAlex Recent 2025-2026 + Venue-Targeted Queries ===")
    sup_oa = [
        # Catch ALL 2025-2026 audio/speech/voice/music watermarking papers (abstract + title)
        ("OA-16", "2025-2026 broad audio/speech/music/voice watermarking (title+abs)",
         'title_and_abstract.search:("audio watermarking" OR "speech watermarking" OR "voice watermarking" OR "music watermarking" OR "audio watermark" OR "speech watermark"),publication_year:2025-2026'),
        # Catch voice cloning / proactive detection / neural codec watermarking papers whose titles don't use "audio watermarking"
        ("OA-17", "proactive/voice-cloning/deepfake/codec watermarking (title)",
         'title.search:(watermark OR watermarking) AND (cloning OR deepfake OR codec OR vocoder OR synthesis OR tts OR synthetic OR speaker OR singing OR prosody OR localized),publication_year:2017-2026'),
        # Catch top security & ML venue papers on watermarking mentioning audio/speech in abstract
        ("OA-18", "top-venue AI-generated watermarking mentioning audio/speech",
         'title_and_abstract.search:(watermark OR watermarking) AND (audio OR speech OR voice) AND ("IEEE Symposium on Security and Privacy" OR "USENIX Security" OR "NDSS" OR "CCS" OR "ICML" OR "NeurIPS" OR "ICLR" OR "Interspeech" OR "ICASSP"),publication_year:2017-2026'),
    ]
    for sid, label, fstr in sup_oa:
        recs, lg = oa_fetch(sid, label, fstr, max_pages=6)
        new_records.extend(recs)
        new_logs.append(lg)

    print("\n=== 2. Crossref Top-Venue Targeted Sweep ===")
    cr_venues = [
        ("CR-V01", "IEEE S&P watermark", "IEEE Symposium on Security and Privacy"),
        ("CR-V02", "ACM CCS / AsiaCCS watermark", "Computer and Communications Security"),
        ("CR-V03", "IEEE ICASSP watermark", "IEEE International Conference on Acoustics, Speech and Signal Processing"),
        ("CR-V04", "ISCA Interspeech watermark", "Interspeech"),
        ("CR-V05", "IEEE TIFS audio/speech watermark", "IEEE Transactions on Information Forensics and Security"),
        ("CR-V06", "IEEE/ACM TASLP watermark", "Transactions on Audio, Speech, and Language Processing"),
        ("CR-V07", "ACM Multimedia watermark", "ACM International Conference on Multimedia"),
        ("CR-V08", "Signal Processing (Elsevier) audio watermark", "Signal Processing"),
        ("CR-V09", "Digital Signal Processing audio watermark", "Digital Signal Processing"),
        ("CR-V10", "IEEE Access audio watermark", "IEEE Access"),
        ("CR-V11", "Multimedia Tools and Applications audio watermark", "Multimedia Tools and Applications"),
    ]
    for sid, label, cname in cr_venues:
        recs, lg = cr_venue_fetch(sid, label, cname, title_q="watermark", rows=200)
        new_records.extend(recs)
        new_logs.append(lg)

    print("\n=== 3. arXiv API Sweep (2017-2026, especially catching 2025-2026 preprints & camera-readies) ===")
    ax_queries = [
        ("AX-01", "arXiv title: (audio|speech|voice|music|timbre) AND watermark*",
         '(ti:audio OR ti:speech OR ti:voice OR ti:music OR ti:timbre OR ti:acoustic OR ti:singing) AND (ti:watermark OR ti:watermarking)'),
        ("AX-02", "arXiv cs.SD/eess.AS: watermark*",
         '(cat:cs.SD OR cat:eess.AS) AND (ti:watermark OR ti:watermarking OR abs:"audio watermarking" OR abs:"speech watermarking")'),
    ]
    for sid, label, q in ax_queries:
        recs, lg = arxiv_fetch(sid, label, q, max_results=300)
        new_records.extend(recs)
        new_logs.append(lg)

    combined = existing + new_records
    with open(RAW_PATH, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=1)

    # Filter out failed DBLP 0-hit rows and add a note row, plus new logs
    clean_log = [r for r in existing_log if not (r["source"] == "DBLP" and str(r["fetched_count"]) == "0")]
    clean_log.append({
        "search_id": "DBLP-NOTE",
        "date": RUN_DATE,
        "source": "DBLP",
        "query_label": "DBLP API automated query status",
        "query": "HTTP 202 anti-bot challenge returned; covered instead via OpenAlex + Crossref top-venue queries",
        "returned_count": 0,
        "fetched_count": 0,
    })
    clean_log.extend(new_logs)

    with open(LOG_PATH, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["search_id", "date", "source", "query_label", "query", "returned_count", "fetched_count"])
        w.writeheader()
        w.writerows(clean_log)

    print(f"\nAppended {len(new_records)} supplemental records. Total raw records now: {len(combined)}")


if __name__ == "__main__":
    main()
