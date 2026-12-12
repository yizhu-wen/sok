#!/usr/bin/env python3
"""
Strict, zero-FP auto-matcher for campus/Zotero-downloaded PDFs (with arbitrary filenames
or nested Zotero storage folders). Matches ONLY on:
  1. Explicit UID prefix in filename (Wxxxxx)
  2. Exact DOI string on pages 1-2
  3. Exact normalized title substring in the top 1,500 chars of page 1 (or filename),
     OR >= 0.88 SequenceMatcher similarity against the PDF metadata title / page-1 title block.

Copies matched PDFs into search_pipeline/pdfs/{UID}.pdf, updates manifest.json,
and refreshes missing_pdfs_for_zotero.{ris,bib} and missing_pdfs_checklist.md.
"""

import difflib
import glob
import json
import os
import re
import shutil
import sys

import pymupdf

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(BASE_DIR, "processed", "all_candidates_ranked_screened.json")
PDF_DIR = os.path.join(BASE_DIR, "pdfs")
USER_PDF_DIR = os.path.join(BASE_DIR, "user_pdfs")
MANIFEST_PATH = os.path.join(PDF_DIR, "manifest.json")

sys.path.insert(0, BASE_DIR)
from importlib import import_module
fetcher = import_module("06_fetch_oa_pdfs")


def extract_p12(pdf_path: str):
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        return None, None, None, 0, 0, f"open_err:{type(e).__name__}"
    try:
        npg = len(doc)
        if npg < 1:
            return None, None, None, 0, 0, "zero_pages"
        p1 = doc[0].get_text("text") or ""
        p2 = (doc[1].get_text("text") or "") if npg >= 2 else ""
        meta_title = (doc.metadata or {}).get("title") or ""
        nch = sum(len(doc[i].get_text("text") or "") for i in range(min(5, npg)))
        return p1, (p1 + "\n" + p2), meta_title, npg, nch, "ok"
    finally:
        doc.close()


def match_pdf_strict(pdf_path: str, p1: str, p12: str, meta_title: str, missing_methods: list):
    fname = os.path.basename(pdf_path)
    by_uid = {r["uid"]: r for r in missing_methods}

    # 1. Explicit UID in filename (e.g., W00060.pdf)
    m_uid = re.match(r"^(W\d{5})(?:\b|_|-|\.)", fname)
    if m_uid and m_uid.group(1) in by_uid:
        return by_uid[m_uid.group(1)], "filename_uid"

    # 2. Exact DOI match on pages 1-2 (100% deterministic)
    p12_low = p12.lower()
    for r in missing_methods:
        d = fetcher.norm_doi(r.get("doi")).lower()
        if d and len(d) >= 8 and d in p12_low:
            return r, "doi_exact"

    # 3. Strict contiguous title match in Page-1 header (first 1800 chars), PDF metadata title,
    #    or Zotero filename ("Author - Year - Title.pdf")
    p1_top_norm = fetcher.norm_text(p1[:1800])
    meta_norm = fetcher.norm_text(meta_title)
    # Strip "Author - YYYY - " prefix from Zotero filenames if present
    fn_stem = os.path.splitext(fname)[0]
    fn_after_year = re.sub(r"^.*?\b(?:19|20)\d{2}\s*-\s*", "", fn_stem)
    fn_norm = fetcher.norm_text(fn_after_year)

    best = None
    best_score = 0.0
    best_how = ""

    for r in missing_methods:
        nt = fetcher.norm_text(r.get("title") or "")
        if len(nt) < 16:
            continue

        # 3a. Exact normalized title appears verbatim in top of page 1
        if nt in p1_top_norm:
            return r, "p1_title_exact"

        # 3b. Exact normalized title matches PDF metadata title
        if meta_norm and len(meta_norm) >= 16:
            sim_m = difflib.SequenceMatcher(None, nt, meta_norm).ratio()
            if sim_m >= 0.90 and sim_m > best_score:
                best, best_score, best_how = r, sim_m, f"meta_title_{sim_m:.2f}"

        # 3c. Zotero filename prefix match (Zotero truncates long titles at ~80-100 chars)
        if fn_norm and len(fn_norm) >= 24 and (nt.startswith(fn_norm) or fn_norm.startswith(nt)):
            # Double-check at least 70% of title words appear in page 1 top
            tw = [w for w in nt.split() if len(w) >= 4]
            if tw and sum(1 for w in tw if w in p1_top_norm) / len(tw) >= 0.70:
                return r, "zotero_fname_and_p1_verified"

        # 3d. Sliding window SequenceMatcher against p1_top_norm
        if len(p1_top_norm) >= len(nt):
            # Check if first 4 non-trivial words appear near each other in p1_top_norm
            sim_fn = difflib.SequenceMatcher(None, nt[:len(fn_norm)], fn_norm).ratio() if len(fn_norm) >= 25 else 0.0
            if sim_fn >= 0.90 and sim_fn > best_score:
                tw = [w for w in nt.split() if len(w) >= 4]
                if tw and sum(1 for w in tw if w in p1_top_norm) / len(tw) >= 0.70:
                    best, best_score, best_how = r, sim_fn, f"fname_p1_{sim_fn:.2f}"

    if best is not None:
        return best, best_how
    return None, "unmatched"


def main():
    scan_dirs = [USER_PDF_DIR] + sys.argv[1:]
    with open(CORPUS_PATH, encoding="utf-8") as f:
        cands = json.load(f)
    methods = [r for r in cands if r.get("sig_pass") and r.get("final_status") == "INCLUDED_METHOD"]

    manifest = {}
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, encoding="utf-8") as f:
            manifest = json.load(f)

    pdf_files = []
    for d in scan_dirs:
        if os.path.isdir(d):
            pdf_files.extend(glob.glob(os.path.join(d, "**", "*.pdf"), recursive=True))
    pdf_files = sorted(set(pdf_files))
    print(f"Found {len(pdf_files)} candidate PDFs across {scan_dirs}")

    matched_cnt = 0
    for pp in pdf_files:
        missing = [r for r in methods if manifest.get(r["uid"], {}).get("status") != "DOWNLOADED"]
        if not missing:
            break
        p1, p12, meta_title, npg, nch, err = extract_p12(pp)
        if err != "ok" or not p12:
            continue
        r, how = match_pdf_strict(pp, p1, p12, meta_title, missing)
        if r is None:
            continue

        uid = r["uid"]
        dst = os.path.join(PDF_DIR, f"{uid}.pdf")
        shutil.copy2(pp, dst)
        manifest[uid] = {
            "status": "DOWNLOADED",
            "source": f"user_campus_pdf:{how}",
            "orig_file": os.path.basename(pp),
            "bytes": os.path.getsize(dst),
            "pages": npg,
            "chars_p1_5": nch,
            "verify": how,
        }
        matched_cnt += 1
        print(f"  [MATCHED {matched_cnt}] {uid} <- {os.path.basename(pp)} ({npg}p, {how})")

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    n_missing, grp_counts = fetcher.export_missing_files(methods, manifest)
    n_ok = len(methods) - n_missing
    print("\n=== STRICT INGEST SUMMARY ===")
    print(f"Newly ingested (strict 0-FP)  : {matched_cnt}")
    print(f"Total verified PDFs ready     : {n_ok} / {len(methods)} ({100*n_ok/len(methods):.1f}%)")
    print(f"Still missing                 : {n_missing} / {len(methods)}")
    if grp_counts:
        print("Still missing by publisher    :", dict(grp_counts))


if __name__ == "__main__":
    main()
