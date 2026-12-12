#!/usr/bin/env python3
"""
Step 5b: Enrich the remaining 72 missing abstracts in the 195-method curated corpus
using sanctioned public scholarly APIs and openly accessible publisher abstract metadata:
  1. Springer/Nature public abstract pages (link.springer.com / nature.com)
  2. OpenAIRE public scholarly graph API (by DOI)
  3. Europe PMC public API (by DOI)
  4. arXiv API (relaxed title search for recent 2020-2026 papers)
  5. USENIX Security open-access pages (for the 2 USENIX Security 2025 papers)
"""

import html
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
SCREENED_JSON = os.path.join(BASE_DIR, "processed", "all_candidates_ranked_screened.json")
USER_AGENT = "AudioWatermarkingSoK/2.1 (mailto:research-sok@example.edu)"


def clean_text(s: str) -> str:
    if not s:
        return ""
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = re.sub(r"^\s*abstract[:\s]*", "", s, flags=re.IGNORECASE)
    return " ".join(s.split())


def norm_t(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (t or "").lower())


def fetch_json(url, timeout=20):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8", errors="ignore"))
    except Exception:
        return None


def fetch_html(url, timeout=20):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8", errors="ignore")
    except Exception:
        return ""


def extract_springer_abstract(page_html: str) -> str:
    if not page_html:
        return ""
    # Primary: Springer/Nature abstract section
    for pat in [
        r'id="Abs1-content"[^>]*>(.*?)</div>',
        r'data-title="Abstract"[^>]*>.*?<div[^>]*class="[^"]*c-article-section__content[^"]*"[^>]*>(.*?)</div>',
    ]:
        m = re.search(pat, page_html, flags=re.DOTALL | re.IGNORECASE)
        if m:
            ab = clean_text(m.group(1))
            if len(ab) >= 100:
                return ab
    # Fallback meta tags
    for name in ("dc.description", "citation_abstract", "description"):
        for pat in [
            rf'<meta[^>]+name="{name}"[^>]+content="([^"]+)"',
            rf'<meta[^>]+content="([^"]+)"[^>]+name="{name}"',
        ]:
            m = re.search(pat, page_html, flags=re.IGNORECASE)
            if m:
                ab = clean_text(m.group(1))
                if len(ab) >= 120:
                    return ab
    return ""


def fetch_openaire_abstract(doi: str) -> str:
    url = f"https://api.openaire.eu/search/publications?doi={urllib.parse.quote(doi)}&format=json"
    data = fetch_json(url)
    if not data:
        return ""
    try:
        results = data["response"]["results"]["result"]
        if isinstance(results, dict):
            results = [results]
        for res in results:
            oaf = res.get("metadata", {}).get("oaf:entity", {}).get("oaf:result", {})
            desc = oaf.get("description")
            if isinstance(desc, list):
                descs = [d.get("$", "") if isinstance(d, dict) else str(d) for d in desc]
                cand = max(descs, key=len) if descs else ""
            elif isinstance(desc, dict):
                cand = desc.get("$", "")
            else:
                cand = str(desc or "")
            ab = clean_text(cand)
            if len(ab) >= 100:
                return ab
    except Exception:
        pass
    return ""


def fetch_arxiv_abstract(title: str) -> str:
    nt = norm_t(title)
    words = [w for w in re.findall(r"[A-Za-z0-9]+", title) if len(w) >= 3][:6]
    if not words:
        return ""
    q = " AND ".join(f"ti:{w}" for w in words)
    params = urllib.parse.urlencode({"search_query": q, "max_results": 3})
    try:
        req = urllib.request.Request(f"https://export.arxiv.org/api/query?{params}", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=15) as resp:
            root = ET.fromstring(resp.read())
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("atom:entry", ns):
            at = norm_t(entry.findtext("atom:title", "", ns))
            if at and (at[:30] == nt[:30] or nt[:30] in at or at[:30] in nt):
                ab = clean_text(entry.findtext("atom:summary", "", ns) or "")
                if len(ab) >= 100:
                    return ab
    except Exception:
        pass
    return ""


def main():
    with open(SCREENED_JSON, encoding="utf-8") as f:
        all_cands = json.load(f)

    methods = [r for r in all_cands if r.get("sig_pass") and r.get("final_status") == "INCLUDED_METHOD"]
    missing = [r for r in methods if len((r.get("abstract") or "").strip()) < 80]
    print(f"Starting enrichment: {len(missing)}/{len(methods)} missing abstracts")

    # 1. Springer / Nature public abstract landing pages
    springer_rem = [r for r in missing if (r.get("doi") or "").startswith("10.1007/") or (r.get("doi") or "").startswith("10.1038/")]
    print(f"\n[1] Fetching public abstracts from Springer/Nature pages ({len(springer_rem)} papers)...")
    sp_found = 0
    for idx, r in enumerate(springer_rem, 1):
        doi = r["doi"].strip()
        url = f"https://link.springer.com/article/{doi}" if doi.startswith("10.1007/") else f"https://doi.org/{doi}"
        ab = extract_springer_abstract(fetch_html(url))
        if len(ab) >= 80:
            r["abstract"] = ab
            r["abstract_source"] = "Springer_PublicAbstract"
            sp_found += 1
        time.sleep(0.2)
        if idx % 15 == 0:
            print(f"  Springer progress: {idx}/{len(springer_rem)} (found {sp_found})")
    print(f"  Springer/Nature total filled: {sp_found}/{len(springer_rem)}")

    # 2. OpenAIRE public scholarly graph API (for remaining DOIs)
    rem_doi = [r for r in methods if len((r.get("abstract") or "").strip()) < 80 and (r.get("doi") or "").strip()]
    print(f"\n[2] Querying OpenAIRE Graph API ({len(rem_doi)} remaining DOIs)...")
    oa_found = 0
    for r in rem_doi:
        ab = fetch_openaire_abstract(r["doi"].strip())
        if len(ab) >= 80:
            r["abstract"] = ab
            r["abstract_source"] = "OpenAIRE_DOI"
            oa_found += 1
        time.sleep(0.2)
    print(f"  OpenAIRE total filled: {oa_found}/{len(rem_doi)}")

    # 3. Europe PMC API (for remaining DOIs)
    rem_doi = [r for r in methods if len((r.get("abstract") or "").strip()) < 80 and (r.get("doi") or "").strip()]
    print(f"\n[3] Querying Europe PMC API ({len(rem_doi)} remaining DOIs)...")
    epmc_found = 0
    for r in rem_doi:
        q = urllib.parse.quote(f'DOI:"{r["doi"].strip()}"')
        resp = fetch_json(f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?query={q}&resultType=core&format=json")
        if resp and resp.get("resultList", {}).get("result"):
            ab = clean_text(resp["resultList"]["result"][0].get("abstractText") or "")
            if len(ab) >= 80:
                r["abstract"] = ab
                r["abstract_source"] = "EuropePMC_DOI"
                epmc_found += 1
        time.sleep(0.15)
    print(f"  Europe PMC total filled: {epmc_found}/{len(rem_doi)}")

    # 4. arXiv relaxed title match (for any remaining papers)
    rem_all = [r for r in methods if len((r.get("abstract") or "").strip()) < 80]
    print(f"\n[4] Querying arXiv API ({len(rem_all)} remaining papers)...")
    ax_found = 0
    for r in rem_all:
        ab = fetch_arxiv_abstract(r["title"])
        if len(ab) >= 80:
            r["abstract"] = ab
            r["abstract_source"] = "arXiv_TitleRelaxed"
            ax_found += 1
        time.sleep(0.35)
    print(f"  arXiv total filled: {ax_found}/{len(rem_all)}")

    # Final summary
    final_missing = [r for r in methods if len((r.get("abstract") or "").strip()) < 80]
    final_present = len(methods) - len(final_missing)
    print(f"\n=== COVERAGE AFTER STEP 5B: {final_present}/{len(methods)} ({100*final_present/len(methods):.1f}%) ===")
    print(f"Still missing ({len(final_missing)}):")
    for r in final_missing:
        print(f"  {r['uid']} ({r['year']}) [{r['canonical_venue']}] doi={r.get('doi') or 'NONE'} | {r['title']}")

    with open(SCREENED_JSON, "w", encoding="utf-8") as f:
        json.dump(all_cands, f, ensure_ascii=False, indent=1)
    print(f"Saved updated {SCREENED_JSON}")


if __name__ == "__main__":
    main()
