#!/usr/bin/env python3
"""
Step 1 of Full-Text Audit:
Extract clean, reading-order, page-numbered plain text for every downloaded PDF in
search_pipeline/pdfs/{UID}.pdf, strip the References/Bibliography section cleanly
(while preserving any Appendix after References if present), and save to
search_pipeline/fulltext_audit/texts/{UID}.txt + extraction_index.json.

Safe to re-run incrementally when new PDFs arrive (skips unchanged PDFs unless --force).
"""

import json
import os
import re
import sys

import pymupdf

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(BASE_DIR, "processed", "all_candidates_ranked_screened.json")
PDF_DIR = os.path.join(BASE_DIR, "pdfs")
MANIFEST_PATH = os.path.join(PDF_DIR, "manifest.json")
OUT_DIR = os.path.join(BASE_DIR, "fulltext_audit")
TEXT_DIR = os.path.join(OUT_DIR, "texts")

# Pattern matching standalone References / Bibliography section headings
REF_HEADING_RE = re.compile(
    r"^\s*(?:[IVXLCDM\d]+\.?\s+)?(?:REFERENCES|References|BIBLIOGRAPHY|Bibliography)\s*$"
)
APP_HEADING_RE = re.compile(
    r"^\s*(?:APPENDIX|Appendix|A\.\s+[A-Z]|SUPPLEMENTARY|Supplementary)\b"
)


def extract_clean_text(pdf_path: str):
    doc = pymupdf.open(pdf_path)
    npg = len(doc)
    pages = []
    for i in range(npg):
        # PyMuPDF default get_text("text") already follows column blocks in reading order
        # much better than sort=True for 2-column IEEE/ACM/Springer papers!
        t = doc[i].get_text("text") or ""
        # Normalize hyphenated line breaks and excess whitespace lightly while keeping line structure
        t = re.sub(r"-\n([a-z])", r"\1", t)
        t = re.sub(r"[ \t]+", " ", t)
        t = re.sub(r"\n{3,}", "\n\n", t).strip()
        pages.append(f"=== [PAGE {i+1}/{npg}] ===\n{t}")
    doc.close()

    full_text = "\n\n".join(pages)
    raw_chars = len(full_text)

    # Strip References section cleanly (only search in the second half of the paper so TOC doesn't match)
    lines = full_text.splitlines()
    ref_start = None
    min_line = int(len(lines) * 0.45)
    for idx in range(min_line, len(lines)):
        if REF_HEADING_RE.match(lines[idx]):
            ref_start = idx
            break

    stripped_ref = False
    if ref_start is not None:
        # Check if there is an Appendix AFTER References
        app_start = None
        for idx in range(ref_start + 5, len(lines)):
            if APP_HEADING_RE.match(lines[idx]):
                # Make sure it's not a bibliography entry starting with "A. Smith"
                if not re.match(r"^\s*A\.\s+[A-Z][a-z]+,", lines[idx]):
                    app_start = idx
                    break
        if app_start is not None:
            kept = lines[:ref_start] + ["\n[... REFERENCES STRIPPED ...]\n"] + lines[app_start:]
        else:
            kept = lines[:ref_start] + ["\n[... REFERENCES STRIPPED ...]"]
        clean_text = "\n".join(kept)
        stripped_ref = True
    else:
        clean_text = full_text

    return clean_text, npg, raw_chars, len(clean_text), stripped_ref


def main():
    force = "--force" in sys.argv
    os.makedirs(TEXT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "raw"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "verified"), exist_ok=True)

    with open(CORPUS_PATH, encoding="utf-8") as f:
        cands = json.load(f)
    by_uid = {r["uid"]: r for r in cands if r.get("sig_pass") and r.get("final_status") == "INCLUDED_METHOD"}

    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)

    dl_uids = sorted(uid for uid, rec in manifest.items() if rec.get("status") == "DOWNLOADED" and uid in by_uid)
    index = {}
    low_text = []

    for uid in dl_uids:
        pdf_path = os.path.join(PDF_DIR, f"{uid}.pdf")
        txt_path = os.path.join(TEXT_DIR, f"{uid}.txt")
        if not os.path.exists(pdf_path):
            continue

        if force or not os.path.exists(txt_path):
            clean_text, npg, raw_c, clean_c, stripped_ref = extract_clean_text(pdf_path)
            r = by_uid[uid]
            header = (
                f"UID: {uid}\n"
                f"TITLE: {r.get('title','')}\n"
                f"YEAR: {r.get('year','')}\n"
                f"VENUE: {r.get('venue','')}\n"
                f"DOI: {r.get('doi','')}\n"
                f"PRE_CLASSIFIED_PARADIGM: {r.get('paradigm','')}\n"
                f"PRE_CLASSIFIED_DOMAIN: {r.get('domain_coarse','')} ({r.get('domain_detail','')})\n"
                f"{'='*72}\n\n"
            )
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(header + clean_text)
        else:
            with open(txt_path, encoding="utf-8") as f:
                clean_text = f.read()
            npg = manifest[uid].get("pages", 0)
            raw_c = len(clean_text)
            clean_c = len(clean_text)
            stripped_ref = "[... REFERENCES STRIPPED ...]" in clean_text

        index[uid] = {
            "uid": uid,
            "txt_path": txt_path,
            "pages": npg,
            "raw_chars": raw_c,
            "clean_chars": clean_c,
            "stripped_ref": stripped_ref,
        }
        if clean_c < 4000:
            low_text.append((uid, npg, clean_c, by_uid[uid]["title"][:60]))

    idx_path = os.path.join(OUT_DIR, "extraction_index.json")
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)

    chars = sorted(v["clean_chars"] for v in index.values())
    print(f"Extracted clean texts: {len(index)} / {len(dl_uids)}")
    print(f"Stripped References  : {sum(1 for v in index.values() if v['stripped_ref'])} / {len(index)}")
    print(f"Clean chars          : min={chars[0]}, p50={chars[len(chars)//2]}, p90={chars[int(len(chars)*0.9)]}, max={chars[-1]}")
    print(f"Low-text PDFs (<4000 chars): {len(low_text)}")
    for x in low_text:
        print(" ", x)


if __name__ == "__main__":
    main()
