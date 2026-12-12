# Module 1 — Literature Search, Screening, and Full-Text Audit

This folder reproduces the systematic review behind Sections 2, 4 and
Appendix C of the paper: the 2017–2026 literature search, the PRISMA-style
screening funnel, the ICORE 2026 / SJR 2025 venue audit, and the two-stage
full-text audit of all 195 curated audio watermarking methods.

## Where the paper's numbers come from

| Paper element | File |
| --- | --- |
| PRISMA funnel (9,279 → 2,969 → 1,022 → 351 → 216), Appendix C (Table 9) | `SEARCH_PIPELINE_REPORT.md`, `logs/search_log.csv` |
| 195 methods / 8 surveys / 13 benchmarks (Table 9) | `processed/included_methods.csv`, `processed/included_surveys.csv`, `processed/included_benchmarks_attacks.csv` |
| Manual boundary exclusions with reasons | `processed/manual_boundary_audit_log.csv`, `processed/excluded_after_significance.csv` |
| Five-dimension design taxonomy, Table 2, Section 4.3 | `fulltext_audit/fulltext_audit_table.csv`, `fulltext_audit/summary_report.md` |
| Per-paper evidence (verbatim quotes with page numbers) | `fulltext_audit/verified/{UID}.json` |

`SEARCH_PIPELINE_REPORT.md` reflects the metadata stage (titles and
abstracts). The full-text audit supersedes its paradigm and domain labels;
all Section 4 statistics come from `fulltext_audit/summary_report.md`
(120 traditional, 53 post-hoc AI, 22 generation-time AI).

## Pipeline

| Step | Script | Output |
| --- | --- | --- |
| 1 | `01_fetch_records.py`, `01b_fetch_top_venues_and_arxiv.py`, `01c_enrich_venues_and_top_conf.py` | `raw/all_raw_records.json`, `logs/search_log.csv` (OpenAlex, Crossref, DBLP, arXiv queries) |
| 2 | `02_dedup_and_analyze_venues.py` | `processed/dedup_all.json`, `processed/candidates_prescreened.json`, `processed/candidate_venues.csv` |
| 3 | `03_verify_rankings_and_screen.py`, `03b_enrich_and_clean_screen.py` | `processed/all_candidates_ranked_screened.{json,csv}` (ICORE 2026 + SJR 2025 + citation criteria) |
| 4 | `04_generate_report_and_p0_stats.py` | `SEARCH_PIPELINE_REPORT.md` |
| 5 | `05_final_curated_corpus_and_report.py`, `05a_enrich_missing_abstracts.py`, `05b_enrich_abstracts_s2_and_public.py` | curated `processed/included_*.csv`, `processed/methods_229_enriched.json` |
| 6 | `06_fetch_oa_pdfs.py`, `06a_fetch_extra_oa_preprints.py`, `06b_ingest_user_pdfs.py` | `pdfs/{UID}.pdf` (not released, see below) |
| 7 | `07_extract_pdf_texts.py` | `fulltext_audit/texts/{UID}.txt` (not released), `fulltext_audit/extraction_index.json` |
| 8 | `08_fulltext_audit_workflow.py` | `fulltext_audit/raw/{UID}.json` (stage 1), `fulltext_audit/verified/{UID}.json` (stage 2) |
| 9 | `09_aggregate_fulltext_audit.py` | `fulltext_audit/fulltext_audit_table.csv`, `fulltext_audit/summary_report.md` |

Reference tables used for the venue audit are in `reference/`
(`icore2026.csv` from the ICORE portal, `sjr_2025_quartiles.csv` and
`sjr_latest.csv` from SCImago).

### Full-text audit (steps 6–9)

Stage 1 extracts the five taxonomy dimensions from each paper's full text into
a fixed JSON schema; every field must cite a verbatim quote with a page
number. Stage 2 runs deterministic quote-grounding and red-flag checks, then
an independent verifier pass re-reads the quotes and the source text and
corrects wrong fields (22 papers, 24 fields; logged under
`_stage2_corrections` in each verified JSON). `08_fulltext_audit_workflow.py`
runs inside an agent-workflow runner that provides `agent()` / `parallel()`;
its stage-1 and stage-2 outputs are released in full, so step 9 can be
re-run without it.

## What is not included

The PDFs (`pdfs/`) and their extracted full texts (`fulltext_audit/texts/`)
are copyrighted by their publishers and are not redistributed. Steps 6–7
re-fetch the open-access PDFs; the remaining papers must be obtained through
a library subscription and dropped into `user_pdfs/`, where
`06b_ingest_user_pdfs.py` matches them to their UIDs.

## Reproducing

```bash
pip install requests pymupdf

# Re-derive the audit table and summary from the released verified JSONs
python 09_aggregate_fulltext_audit.py

# Re-run the search from scratch: run the scripts in the order of the
# table above. Needs network access; counts drift as the indexes update.
export UNPAYWALL_EMAIL=you@example.org   # needed by step 6 only
python 01_fetch_records.py
python 01b_fetch_top_venues_and_arxiv.py
# ... through 07_extract_pdf_texts.py
```

Every script resolves paths relative to this folder; set `SOK_LIT_DIR` to
run them from elsewhere.
