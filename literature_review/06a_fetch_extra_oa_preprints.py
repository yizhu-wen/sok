#!/usr/bin/env python3
"""
Second legal OA pass:
1. Grab the 4 confirmed OA URLs (W02968 USENIX, W02969 USENIX, W02908 arXiv, W00701 arXiv).
2. Query OpenAlex API by title with filter=open_access.is_oa:true for every remaining missing
   paper to catch author-posted arXiv / HAL / PMC / institutional-repo preprints whose
   OpenAlex record wasn't linked to the publisher DOI.
3. Verify every PDF strictly via PyMuPDF (title match on pages 1-2), update manifest.json,
   and regenerate missing_pdfs_for_zotero.{ris,bib} and missing_pdfs_checklist.md.
"""

import concurrent.futures
import difflib
import json
import os
import sys
import time

import requests

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
from importlib import import_module
fetcher = import_module("06_fetch_oa_pdfs")

KNOWN_OA = {
    "W02968": [("usenix_oa", "https://www.usenix.org/conference/usenixsecurity25/presentation/zong")],
    "W02969": [("usenix_oa", "https://www.usenix.org/conference/usenixsecurity25/presentation/guo-hanqing")],
    "W02908": [("arxiv_known", "https://arxiv.org/pdf/2305.05152.pdf")],
    "W00701": [("arxiv_known", "https://arxiv.org/pdf/2510.21115.pdf")],
}


def find_oa_preprint_openalex(r):
    uid = r["uid"]
    title = (r.get("title") or "").strip()
    nt_target = fetcher.norm_text(title)
    urls = list(KNOWN_OA.get(uid, []))
    sess = requests.Session()
    try:
        resp = sess.get(
            "https://api.openalex.org/works",
            params={
                "search": title,
                "filter": "open_access.is_oa:true",
                "per-page": 5,
                "select": "title,doi,open_access,best_oa_location,locations",
                "mailto": fetcher.EMAIL,
            },
            headers=fetcher.HEADERS,
            timeout=20,
        )
        if resp.status_code == 200:
            for w in resp.json().get("results", []):
                wt = w.get("title") or ""
                nt_cand = fetcher.norm_text(wt)
                ratio = difflib.SequenceMatcher(None, nt_target, nt_cand).ratio()
                if ratio < 0.86 and not (len(nt_target) >= 25 and (nt_target in nt_cand or nt_cand in nt_target)):
                    continue
                bol = w.get("best_oa_location") or {}
                if bol.get("pdf_url"):
                    urls.append(("oa_title_best_pdf", bol["pdf_url"]))
                for loc in (w.get("locations") or []):
                    pu = loc.get("pdf_url")
                    lu = loc.get("landing_page_url")
                    ap = fetcher.arxiv_pdf_from_url(lu or "") or fetcher.arxiv_pdf_from_url(pu or "")
                    if ap:
                        urls.append(("oa_title_arxiv", ap))
                    if pu:
                        urls.append(("oa_title_loc_pdf", pu))
                oa_url = (w.get("open_access") or {}).get("oa_url")
                if oa_url:
                    ap = fetcher.arxiv_pdf_from_url(oa_url)
                    if ap:
                        urls.append(("oa_title_oa_arxiv", ap))
                    elif oa_url.lower().endswith(".pdf"):
                        urls.append(("oa_title_oa_pdf", oa_url))
    except Exception:
        pass

    dedup = fetcher.dedup_urls(urls)
    for src, u in dedup[:6]:
        ok, reason, payload = fetcher.download_and_verify(u, uid, title, r.get("doi") or "", sess)
        if ok:
            data, final_url, npg, nch = payload
            with open(os.path.join(fetcher.PDF_DIR, f"{uid}.pdf"), "wb") as f:
                f.write(data)
            return uid, {
                "status": "DOWNLOADED",
                "source": src,
                "url": final_url,
                "bytes": len(data),
                "pages": npg,
                "chars_p1_5": nch,
                "verify": reason,
            }
    return uid, None


def main():
    with open(fetcher.CORPUS_PATH, encoding="utf-8") as f:
        cands = json.load(f)
    methods = [r for r in cands if r.get("sig_pass") and r.get("final_status") == "INCLUDED_METHOD"]
    with open(fetcher.MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)

    missing = [r for r in methods if manifest.get(r["uid"], {}).get("status") != "DOWNLOADED"]
    print(f"Checking {len(missing)} remaining papers for legal OA / arXiv preprints via OpenAlex title search...")

    new_hits = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for uid, rec in ex.map(find_oa_preprint_openalex, missing):
            if rec:
                manifest[uid] = rec
                new_hits += 1
                print(f"  [EXTRA OA HIT {new_hits}] {uid} -> {rec['source']} | {rec['url']} ({rec['pages']}p, {rec['verify']})")

    with open(fetcher.MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    n_missing, grp_counts = fetcher.export_missing_files(methods, manifest)
    n_ok = len(methods) - n_missing
    print("\n=== UPDATED SUMMARY ===")
    print(f"Newly recovered in pass 2         : {new_hits}")
    print(f"Total verified OA PDFs downloaded : {n_ok} / {len(methods)} ({100*n_ok/len(methods):.1f}%)")
    print(f"Remaining needing campus access   : {n_missing} / {len(methods)} ({100*n_missing/len(methods):.1f}%)")
    print("Missing by publisher:", dict(grp_counts))


if __name__ == "__main__":
    main()
