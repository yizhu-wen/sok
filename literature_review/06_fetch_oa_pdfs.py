#!/usr/bin/env python3
"""
Step 1 of Full-Text Audit (Plan C):
Politely fetch all legally Open-Access full-text PDFs for the 195 curated methods
from sanctioned public scholarly sources:
  1. Direct arXiv DOI (10.48550/arXiv.*)
  2. OpenAlex API OA locations (arXiv, ISCA, USENIX, ACL, AAAI, IJCAI, MDPI, PMC, HAL, repos)
  3. Unpaywall API (legal OA PDFs & institutional repositories)
  4. USENIX Security open-access proceedings & ISCA Interspeech open-access archive
  5. Exact-title arXiv API search (strict >=0.90 normalized title match) for author preprints

Strictly verifies every downloaded PDF with PyMuPDF (magic header, size, page count,
extractable text, and title-token match on pages 1-2). Never bypasses paywalls,
CAPTCHAs, or anti-bot gates.

Outputs:
  - search_pipeline/pdfs/{UID}.pdf
  - search_pipeline/pdfs/manifest.json
  - search_pipeline/missing_pdfs_for_zotero.ris
  - search_pipeline/missing_pdfs_for_zotero.bib
  - search_pipeline/missing_pdfs_checklist.md
"""

import concurrent.futures
import difflib
import html
import json
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter

import pymupdf
import requests

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(BASE_DIR, "processed", "all_candidates_ranked_screened.json")
PDF_DIR = os.path.join(BASE_DIR, "pdfs")
USER_PDF_DIR = os.path.join(BASE_DIR, "user_pdfs")
MANIFEST_PATH = os.path.join(PDF_DIR, "manifest.json")

# Unpaywall requires a contact address; set your own via the environment.
EMAIL = os.environ.get("UNPAYWALL_EMAIL", "")
HEADERS = {
    "User-Agent": f"AudioWatermarkingSoK-AcademicAudit/1.0 (mailto:{EMAIL})",
    "Accept": "application/pdf,application/json,text/html;q=0.9,*/*;q=0.8",
}

STOPWORDS = {
    "with", "from", "that", "this", "based", "using", "into", "over", "under",
    "for", "and", "the", "audio", "speech", "watermarking", "watermark",
    "robust", "digital", "method", "scheme", "algorithm", "system", "approach",
    "novel", "against", "attacks", "attack", "via", "towards", "toward",
}


def norm_text(s: str) -> str:
    s = html.unescape(s or "").lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_doi(doi: str) -> str:
    d = (doi or "").strip()
    d = re.sub(r"^https?://(dx\.)?doi\.org/", "", d, flags=re.I)
    return d.strip()


def arxiv_pdf_from_url(url: str):
    if not url:
        return None
    m = re.search(r"arxiv\.org/(?:abs|pdf|html)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", url, re.I)
    if m:
        return f"https://arxiv.org/pdf/{m.group(1)}.pdf"
    m = re.search(r"10\.48550/arxiv\.([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", url, re.I)
    if m:
        return f"https://arxiv.org/pdf/{m.group(1)}.pdf"
    return None


def verify_pdf_bytes(data: bytes, expected_title: str, expected_doi: str = ""):
    """Validate that downloaded bytes are a genuine, readable PDF matching the target paper."""
    if not data or len(data) < 15_000:
        return False, "too_small", 0, 0
    if not data[:1024].lstrip().startswith(b"%PDF-"):
        return False, "not_pdf_header", 0, 0
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as e:
        return False, f"pymupdf_open_err:{type(e).__name__}", 0, 0

    try:
        n_pages = len(doc)
        if n_pages < 1:
            return False, "zero_pages", 0, 0
        p12_text = ""
        for i in range(min(2, n_pages)):
            p12_text += " " + (doc[i].get_text("text") or "")
        total_chars = sum(len(doc[i].get_text("text") or "") for i in range(min(n_pages, 5)))
    finally:
        doc.close()

    if total_chars < 600 and n_pages < 2:
        return False, "too_little_text", n_pages, total_chars

    norm_p12 = norm_text(p12_text)
    if not norm_p12:
        # Scanned PDF without OCR layer — reject for automated text audit
        return False, "no_extractable_text_ocr_needed", n_pages, total_chars

    # Check DOI exact match first (very strong signal)
    ndoi = norm_doi(expected_doi).lower()
    if ndoi and ndoi in p12_text.lower():
        return True, "verified_doi_match", n_pages, total_chars

    # Title token overlap check (using all tokens len >= 3, plus distinctive words)
    all_words = [w for w in norm_text(expected_title).split() if len(w) >= 3]
    distinct_words = [w for w in all_words if w not in STOPWORDS]
    check_words = distinct_words if len(distinct_words) >= 3 else all_words
    if not check_words:
        return True, "verified_short_title", n_pages, total_chars

    matched = sum(1 for w in check_words if w in norm_p12)
    ratio = matched / len(check_words)
    if ratio >= 0.55 or (len(check_words) <= 3 and matched >= 2):
        return True, f"verified_title_ratio_{ratio:.2f}", n_pages, total_chars

    return False, f"title_mismatch_{ratio:.2f}", n_pages, total_chars


def download_and_verify(url: str, uid: str, title: str, doi: str, session: requests.Session):
    """Politely fetch a single legal OA PDF URL and verify it."""
    if not url or not url.startswith("http"):
        return False, "invalid_url", None
    try:
        resp = session.get(url, headers=HEADERS, timeout=25, allow_redirects=True)
    except Exception as e:
        return False, f"req_err:{type(e).__name__}", None

    if resp.status_code != 200:
        return False, f"http_{resp.status_code}", None

    ctype = (resp.headers.get("Content-Type") or "").lower()
    data = resp.content

    # If HTML returned on an open-access landing page (e.g. ISCA, USENIX, AAAI, ACL, PMC),
    # try extracting one explicit PDF link from the page (never solving CAPTCHAs/Cloudflare)
    if not data[:1024].lstrip().startswith(b"%PDF-") and ("html" in ctype or b"<html" in data[:2000].lower()):
        html_txt = data.decode("utf-8", errors="ignore")
        if any(k in html_txt.lower() for k in ("captcha", "cloudflare", "just a moment", "verify you are human", "challenge-platform")):
            return False, "anti_bot_gate_skipped", None
        pdf_links = []
        # Check citation_pdf_url meta tag first (standard Google Scholar / OJS / USENIX / ISCA / Springer OA)
        for m in re.finditer(r'<meta[^>]+name=["\']citation_pdf_url["\'][^>]+content=["\']([^"\']+)["\']', html_txt, re.I):
            pdf_links.append(urllib.parse.urljoin(resp.url, html.unescape(m.group(1))))
        for m in re.finditer(r'<meta[^>]+content=["\']([^"\']+)["\'][^>]+name=["\']citation_pdf_url["\']', html_txt, re.I):
            pdf_links.append(urllib.parse.urljoin(resp.url, html.unescape(m.group(1))))
        # Fallback: href ending with .pdf on same open host (usenix, isca-archive, aclanthology, ijcai, arxiv)
        if any(h in resp.url.lower() for h in ("usenix.org", "isca-archive.org", "aclanthology.org", "ijcai.org", "openreview.net", "arxiv.org")):
            for m in re.finditer(r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']', html_txt, re.I):
                pdf_links.append(urllib.parse.urljoin(resp.url, html.unescape(m.group(1))))
        seen = set()
        for pl in pdf_links:
            if pl in seen or pl == url:
                continue
            seen.add(pl)
            try:
                r2 = session.get(pl, headers=HEADERS, timeout=25, allow_redirects=True)
                if r2.status_code == 200 and r2.content[:1024].lstrip().startswith(b"%PDF-"):
                    ok, reason, npg, nch = verify_pdf_bytes(r2.content, title, doi)
                    if ok:
                        return True, reason, (r2.content, pl, npg, nch)
            except Exception:
                continue
        return False, "html_no_oa_pdf", None

    ok, reason, npg, nch = verify_pdf_bytes(data, title, doi)
    if ok:
        return True, reason, (data, resp.url, npg, nch)
    return False, reason, None


def fetch_openalex_candidates(methods):
    """Batch query OpenAlex API (40 DOIs per call) for OA PDF locations."""
    candidates = {r["uid"]: [] for r in methods}
    doi_to_uids = {}
    for r in methods:
        d = norm_doi(r.get("doi"))
        if d:
            doi_to_uids.setdefault(d.lower(), []).append(r["uid"])
            apdf = arxiv_pdf_from_url(d)
            if apdf:
                candidates[r["uid"]].append(("doi_arxiv", apdf))

    dois = list(doi_to_uids.keys())
    sess = requests.Session()
    for i in range(0, len(dois), 35):
        batch = dois[i:i + 35]
        filt = "|".join(f"https://doi.org/{d}" for d in batch)
        try:
            resp = sess.get(
                "https://api.openalex.org/works",
                params={
                    "filter": f"doi:{filt}",
                    "per-page": 50,
                    "select": "doi,open_access,best_oa_location,locations",
                    "mailto": EMAIL,
                },
                headers=HEADERS,
                timeout=30,
            )
            if resp.status_code != 200:
                continue
            for w in resp.json().get("results", []):
                wd = norm_doi(w.get("doi") or "").lower()
                uids = doi_to_uids.get(wd, [])
                if not uids:
                    continue
                urls = []
                bol = w.get("best_oa_location") or {}
                if bol.get("pdf_url"):
                    urls.append(("openalex_best_pdf", bol["pdf_url"]))
                for loc in (w.get("locations") or []):
                    pu = loc.get("pdf_url")
                    lu = loc.get("landing_page_url")
                    ap = arxiv_pdf_from_url(lu or "") or arxiv_pdf_from_url(pu or "")
                    if ap:
                        urls.append(("openalex_arxiv", ap))
                    if pu:
                        urls.append(("openalex_loc_pdf", pu))
                    elif lu and loc.get("is_oa"):
                        urls.append(("openalex_oa_landing", lu))
                oa_url = (w.get("open_access") or {}).get("oa_url")
                if oa_url:
                    ap = arxiv_pdf_from_url(oa_url)
                    if ap:
                        urls.append(("openalex_oa_arxiv", ap))
                    urls.append(("openalex_oa_url", oa_url))
                for u in uids:
                    candidates[u].extend(urls)
        except Exception as e:
            print(f"  [OpenAlex batch {i} warn]: {e}")
        time.sleep(0.15)
    return candidates


def fetch_unpaywall_for_one(r):
    d = norm_doi(r.get("doi"))
    if not d:
        return r["uid"], []
    urls = []
    try:
        resp = requests.get(
            f"https://api.unpaywall.org/v2/{urllib.parse.quote(d, safe='')}",
            params={"email": EMAIL},
            headers=HEADERS,
            timeout=15,
        )
        if resp.status_code == 200:
            j = resp.json()
            bol = j.get("best_oa_location") or {}
            if bol.get("url_for_pdf"):
                urls.append(("unpaywall_best_pdf", bol["url_for_pdf"]))
            for loc in (j.get("oa_locations") or []):
                pu = loc.get("url_for_pdf")
                lu = loc.get("url_for_landing_page")
                ap = arxiv_pdf_from_url(lu or "") or arxiv_pdf_from_url(pu or "")
                if ap:
                    urls.append(("unpaywall_arxiv", ap))
                if pu:
                    urls.append(("unpaywall_loc_pdf", pu))
                elif lu and any(h in lu.lower() for h in ("isca-archive.org", "usenix.org", "aclanthology.org", "ijcai.org")):
                    urls.append(("unpaywall_oa_landing", lu))
    except Exception:
        pass
    return r["uid"], urls


def fetch_arxiv_exact_title(title: str, sess: requests.Session):
    """Search arXiv API for an exact-title preprint match (>= 0.90 normalized ratio)."""
    clean_t = re.sub(r"[^\w\s-]", " ", title or "")
    words = [w for w in clean_t.split() if len(w) >= 3][:10]
    if len(words) < 3:
        return None
    q = " AND ".join(f"ti:{w}" for w in words[:7])
    try:
        resp = sess.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": q, "max_results": 3},
            headers=HEADERS,
            timeout=20,
        )
        if resp.status_code != 200:
            return None
        root = ET.fromstring(resp.text)
        ns = {"a": "http://www.w3.org/2005/Atom"}
        nt_target = norm_text(title)
        for entry in root.findall("a:entry", ns):
            et = entry.findtext("a:title", "", ns)
            eid = entry.findtext("a:id", "", ns)
            nt_cand = norm_text(et)
            ratio = difflib.SequenceMatcher(None, nt_target, nt_cand).ratio()
            if ratio >= 0.90 or (len(nt_target) >= 25 and (nt_target in nt_cand or nt_cand in nt_target)):
                ap = arxiv_pdf_from_url(eid)
                if ap:
                    return ap
    except Exception:
        return None
    return None


def dedup_urls(url_list):
    """Deduplicate and prioritize arXiv & direct PDF links first."""
    def score(item):
        src, u = item
        ul = (u or "").lower()
        if "arxiv.org/pdf" in ul:
            return 0
        if any(h in ul for h in ("isca-archive.org", "usenix.org", "aclanthology.org", "ijcai.org", "ojs.aaai.org", "openreview.net")):
            return 1
        if ul.endswith(".pdf") or "/pdf" in ul:
            return 2
        return 3

    seen = set()
    out = []
    for src, u in sorted(url_list, key=score):
        if not u or u in seen:
            continue
        seen.add(u)
        out.append((src, u))
    return out


def export_missing_files(methods, manifest):
    """Generate RIS, BibTeX, and Markdown checklist for remaining paywalled papers."""
    missing = [r for r in methods if manifest.get(r["uid"], {}).get("status") != "DOWNLOADED"]
    missing.sort(key=lambda r: r["uid"])

    # 1. RIS file (Zotero native import)
    ris_lines = []
    for r in missing:
        doi = norm_doi(r.get("doi"))
        vtype = (r.get("venue_type") or "").lower()
        ty = "CONF" if "conf" in vtype or "symp" in vtype or "proc" in vtype else "JOUR"
        ris_lines.append(f"TY  - {ty}")
        ris_lines.append(f"ID  - {r['uid']}")
        ris_lines.append(f"TI  - {(r.get('title') or '').strip()}")
        for au in (r.get("authors") or []):
            ris_lines.append(f"AU  - {au.strip()}")
        if r.get("year"):
            ris_lines.append(f"PY  - {r['year']}")
        if r.get("venue"):
            ris_lines.append(f"JO  - {html.unescape(r['venue']).strip()}")
        if doi:
            ris_lines.append(f"DO  - {doi}")
            ris_lines.append(f"UR  - https://doi.org/{doi}")
        ris_lines.append(f"N1  - UID:{r['uid']} | Paradigm:{r.get('paradigm','')} | Domain:{r.get('domain_coarse','')}")
        ris_lines.append("ER  - ")
        ris_lines.append("")

    ris_path = os.path.join(BASE_DIR, "missing_pdfs_for_zotero.ris")
    with open(ris_path, "w", encoding="utf-8") as f:
        f.write("\n".join(ris_lines))

    # 2. BibTeX file (citation key = UID)
    bib_lines = []
    for r in missing:
        doi = norm_doi(r.get("doi"))
        vtype = (r.get("venue_type") or "").lower()
        etype = "inproceedings" if ("conf" in vtype or "symp" in vtype or "proc" in vtype) else "article"
        vfield = "booktitle" if etype == "inproceedings" else "journal"
        authors_str = " and ".join(a.strip() for a in (r.get("authors") or []))
        title_clean = (r.get("title") or "").replace("{", "").replace("}", "").strip()
        venue_clean = html.unescape(r.get("venue") or "").replace("&", r"\&").strip()
        bib_lines.append(f"@{etype}{{{r['uid']},")
        bib_lines.append(f"  title = {{{{{title_clean}}}}},")
        if authors_str:
            bib_lines.append(f"  author = {{{authors_str}}},")
        if r.get("year"):
            bib_lines.append(f"  year = {{{r['year']}}},")
        if venue_clean:
            bib_lines.append(f"  {vfield} = {{{venue_clean}}},")
        if doi:
            bib_lines.append(f"  doi = {{{doi}}},")
            bib_lines.append(f"  url = {{https://doi.org/{doi}}},")
        bib_lines.append(f"  note = {{UID:{r['uid']}}}")
        bib_lines.append("}")
        bib_lines.append("")

    bib_path = os.path.join(BASE_DIR, "missing_pdfs_for_zotero.bib")
    with open(bib_path, "w", encoding="utf-8") as f:
        f.write("\n".join(bib_lines))

    # 3. Markdown checklist grouped by publisher
    def pub_group(r):
        d = norm_doi(r.get("doi")).lower()
        if d.startswith("10.1109/"): return "IEEE"
        if d.startswith("10.1007/"): return "Springer"
        if d.startswith("10.1016/"): return "Elsevier"
        if d.startswith("10.1145/"): return "ACM"
        return "Other"

    grp_counts = Counter(pub_group(r) for r in missing)
    md_lines = [
        "# Remaining Paywalled Papers Needing Institutional PDF Access",
        "",
        f"- **Already downloaded & verified (legal OA):** {195 - len(missing)} / 195",
        f"- **Remaining needing institutional access:** {len(missing)} / 195",
        "- **Publisher breakdown:** " + ", ".join(f"{k}: {v}" for k, v in grp_counts.most_common()),
        "",
        "## Quick Batch Download via Zotero (Recommended)",
        "1. Connect to your university campus network or VPN.",
        "2. Open **Zotero** -> `File` -> `Import...` -> select `missing_pdfs_for_zotero.ris` (or `.bib`).",
        "3. Select all imported items -> Right-click -> **Find Available PDF**.",
        "4. Export or copy the downloaded PDFs (any filenames are fine!) into `search_pipeline/user_pdfs/`.",
        "5. Tell Antigravity to run `06b_ingest_user_pdfs.py` to auto-match every PDF to its exact `Wxxxxx` UID!",
        "",
        "| # | UID | Publisher | Year | Paradigm | Venue | Title | DOI |",
        "|---:|---|---|---:|---|---|---|---|",
    ]
    for idx, r in enumerate(missing, 1):
        d = norm_doi(r.get("doi"))
        dlink = f"[{d}](https://doi.org/{d})" if d else "—"
        title = (r.get("title") or "").replace("|", "\\|").strip()
        venue = html.unescape(r.get("venue") or "").replace("|", "\\|").strip()
        md_lines.append(f"| {idx} | `{r['uid']}` | {pub_group(r)} | {r.get('year','')} | {r.get('paradigm','')} | {venue} | {title} | {dlink} |")

    md_path = os.path.join(BASE_DIR, "missing_pdfs_checklist.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return len(missing), grp_counts


def main():
    os.makedirs(PDF_DIR, exist_ok=True)
    os.makedirs(USER_PDF_DIR, exist_ok=True)

    with open(CORPUS_PATH, encoding="utf-8") as f:
        cands = json.load(f)
    methods = [r for r in cands if r.get("sig_pass") and r.get("final_status") == "INCLUDED_METHOD"]
    print(f"Loaded {len(methods)} curated methods.")

    manifest = {}
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, encoding="utf-8") as f:
            manifest = json.load(f)

    # Check if any existing {UID}.pdf files are already valid
    for r in methods:
        uid = r["uid"]
        p = os.path.join(PDF_DIR, f"{uid}.pdf")
        if os.path.exists(p) and manifest.get(uid, {}).get("status") == "DOWNLOADED":
            continue
        elif os.path.exists(p):
            with open(p, "rb") as f:
                ok, reason, npg, nch = verify_pdf_bytes(f.read(), r["title"], r.get("doi") or "")
            if ok:
                manifest[uid] = {"status": "DOWNLOADED", "source": "existing", "pages": npg, "chars_p1_5": nch, "verify": reason}

    todo = [r for r in methods if manifest.get(r["uid"], {}).get("status") != "DOWNLOADED"]
    print(f"Step A: Discovering legal OA URLs for {len(todo)} papers via OpenAlex + Unpaywall...")
    oa_cands = fetch_openalex_candidates(todo)

    # Add known direct open-access proceedings landing URLs
    for r in todo:
        uid = r["uid"]
        d = norm_doi(r.get("doi"))
        if d.lower().startswith("10.21437/"):  # ISCA Interspeech open access
            oa_cands[uid].append(("doi_isca_oa", f"https://doi.org/{d}"))
        elif d.lower().startswith("10.18653/"):  # ACL Anthology open access
            oa_cands[uid].append(("doi_acl_oa", f"https://doi.org/{d}"))
        elif d.lower().startswith("10.24963/"):  # IJCAI open access
            oa_cands[uid].append(("doi_ijcai_oa", f"https://doi.org/{d}"))
        elif d.lower().startswith("10.1609/"):  # AAAI open access
            oa_cands[uid].append(("doi_aaai_oa", f"https://doi.org/{d}"))
        elif uid == "W02968":  # USENIX Security 2025 AudioMarkNet
            oa_cands[uid].append(("usenix_oa", "https://www.usenix.org/conference/usenixsecurity25/presentation/gao-yifan"))
            oa_cands[uid].append(("usenix_oa", "https://www.usenix.org/system/files/usenixsecurity25-gao-yifan.pdf"))
        elif uid == "W02969":  # USENIX Security 2025 AUDIO WATERMARK
            oa_cands[uid].append(("usenix_oa", "https://www.usenix.org/conference/usenixsecurity25/presentation/chen-weifei"))
            oa_cands[uid].append(("usenix_oa", "https://www.usenix.org/system/files/usenixsecurity25-chen-weifei.pdf"))

    # Unpaywall parallel lookup
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for uid, ulist in ex.map(fetch_unpaywall_for_one, todo):
            oa_cands[uid].extend(ulist)

    have_cands = sum(1 for r in todo if oa_cands.get(r["uid"]))
    print(f"  Discovered OA candidate URLs for {have_cands}/{len(todo)} papers.")

    print("Step B: Downloading & verifying OA candidate PDFs...")
    def process_oa(r):
        uid = r["uid"]
        urls = dedup_urls(oa_cands.get(uid, []))
        if not urls:
            return uid, None, "no_oa_url"
        sess = requests.Session()
        errors = []
        for src, u in urls[:6]:
            ok, reason, payload = download_and_verify(u, uid, r["title"], r.get("doi") or "", sess)
            if ok:
                data, final_url, npg, nch = payload
                out_path = os.path.join(PDF_DIR, f"{uid}.pdf")
                with open(out_path, "wb") as f:
                    f.write(data)
                return uid, {
                    "status": "DOWNLOADED",
                    "source": src,
                    "url": final_url,
                    "bytes": len(data),
                    "pages": npg,
                    "chars_p1_5": nch,
                    "verify": reason,
                }, None
            errors.append(f"{src}:{reason}")
        return uid, None, "; ".join(errors[:4])

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for uid, rec, err in ex.map(process_oa, todo):
            if rec:
                manifest[uid] = rec
            else:
                manifest[uid] = {"status": "MISSING", "reason": err}

    dl_after_oa = sum(1 for r in methods if manifest.get(r["uid"], {}).get("status") == "DOWNLOADED")
    print(f"  Verified OA PDFs after OpenAlex+Unpaywall: {dl_after_oa}/195")

    # Step C: Exact-title arXiv preprint lookup for remaining papers!
    still_missing = [r for r in methods if manifest.get(r["uid"], {}).get("status") != "DOWNLOADED"]
    print(f"Step C: Checking arXiv API for exact-title author preprints among {len(still_missing)} remaining papers...")
    sess = requests.Session()
    arxiv_hits = 0
    for idx, r in enumerate(still_missing, 1):
        uid = r["uid"]
        apdf = fetch_arxiv_exact_title(r["title"], sess)
        if apdf:
            ok, reason, payload = download_and_verify(apdf, uid, r["title"], r.get("doi") or "", sess)
            if ok:
                data, final_url, npg, nch = payload
                with open(os.path.join(PDF_DIR, f"{uid}.pdf"), "wb") as f:
                    f.write(data)
                manifest[uid] = {
                    "status": "DOWNLOADED",
                    "source": "arxiv_exact_title",
                    "url": final_url,
                    "bytes": len(data),
                    "pages": npg,
                    "chars_p1_5": nch,
                    "verify": reason,
                }
                arxiv_hits += 1
                print(f"  [arXiv HIT {arxiv_hits}] {uid} -> {final_url} ({npg}p, {reason})")
        time.sleep(0.35)
        if idx % 30 == 0:
            print(f"  ...checked {idx}/{len(still_missing)} on arXiv ({arxiv_hits} hits so far)")

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    n_missing, grp_counts = export_missing_files(methods, manifest)
    n_ok = len(methods) - n_missing
    print("\n=== SUMMARY ===")
    print(f"Verified legal OA PDFs downloaded : {n_ok} / {len(methods)} ({100*n_ok/len(methods):.1f}%)")
    print(f"Remaining needing campus access   : {n_missing} / {len(methods)} ({100*n_missing/len(methods):.1f}%)")
    print("Missing by publisher:", dict(grp_counts))


if __name__ == "__main__":
    main()
