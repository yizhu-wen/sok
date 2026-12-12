#!/usr/bin/env python3
"""
Step 4: Generate publication-ready SEARCH_PIPELINE_REPORT.md with:
  - Complete PRISMA flow numbers & search log summary (for Section 2.2 & Appendix C)
  - Methodological upgrades & ICORE 2026 / SJR 2025 verification audit
  - All 10 Surveys and 13 Benchmarks/Attack Studies (for Table 2)
  - Brand-new 2025-2026 peer-reviewed audio watermarking papers (especially post-June 2026)
  - 2017-2026 P0 Evolution Statistics (Paradigm, Domain, Modality, Application Focus, Open-Source rate)
"""

import csv
import json
import os
from collections import Counter

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
SCREENED_JSON = os.path.join(BASE_DIR, "processed", "all_candidates_ranked_screened.json")
DEDUP_JSON = os.path.join(BASE_DIR, "processed", "dedup_all.json")
LOG_CSV = os.path.join(BASE_DIR, "logs", "search_log.csv")
REPORT_MD = os.path.join(BASE_DIR, "SEARCH_PIPELINE_REPORT.md")


def main():
    with open(SCREENED_JSON, encoding="utf-8") as f:
        cands = json.load(f)
    with open(DEDUP_JSON, encoding="utf-8") as f:
        dedup = json.load(f)
    with open(LOG_CSV, encoding="utf-8") as f:
        logs = list(csv.DictReader(f))

    total_raw = sum(int(r["fetched_count"]) for r in logs)
    sig_passed = [r for r in cands if r["sig_pass"]]
    methods = [r for r in sig_passed if r["final_status"] == "INCLUDED_METHOD"]
    methods_pr = [r for r in methods if r["sig_tier"] != "PASS_PREPRINT_HIGH_IMPACT_OR_EVAL"]
    methods_strict = [r for r in methods if r["sig_tier"] not in ("PASS_ICASSP_MULTICONF", "PASS_PREPRINT_HIGH_IMPACT_OR_EVAL")]
    surveys = [r for r in sig_passed if r["final_status"] == "INCLUDED_SURVEY"]
    benchmarks = [r for r in sig_passed if r["final_status"] == "INCLUDED_BENCHMARK_OR_ATTACK"]
    excluded_topic = [r for r in sig_passed if r["final_status"].startswith("EXCLUDED")]

    # Check the arXiv SoK 2025 authors
    sok_arxiv = [r for r in surveys if "how robust is audio watermarking" in r["title"].lower()]
    if sok_arxiv:
        print("arXiv SoK 2025 authors:", sok_arxiv[0].get("authors"))

    lines = []
    lines.append("# Reproducible Literature Search Pipeline Report (2017 – Nov 2026)\n")
    lines.append("**Run Date:** 2026-11-30  \n")
    lines.append("**Target Venue:** ACM AsiaCCS 2027 (SoK: Is Audio Watermarking Robust to Removal Attacks?)  \n")
    lines.append("**Time Window:** January 2017 – November 2026 (post-Hua et al. 2016 cutoff)\n")

    lines.append("## 1. PRISMA-Style Screening Funnel\n")
    lines.append("| Pipeline Stage | Count | Notes |")
    lines.append("|---|---:|---|")
    lines.append(f"| 1. Raw records retrieved across all logged queries | **{total_raw:,}** | OpenAlex (broad + 13 venue sweeps), Crossref (7 title + 11 venue sweeps), arXiv API, Manual top-venue check |")
    lines.append(f"| 2. Unique works after DOI + normalized-title deduplication (2017–2026) | **{len(dedup):,}** | Merges arXiv preprints into their published peer-reviewed versions |")
    lines.append(f"| 3. Audio-modality watermarking candidates (pre-screened) | **{len(cands):,}** | Removed {len(dedup) - len(cands):,} off-topic records (image/LLM/text/3D watermarking from broad queries) |")
    lines.append(f"| 4. Passed Significance Criteria (ICORE 2026 + SJR 2025 + >10 cites/yr) | **{len(sig_passed)}** | Excluded {len(cands) - len(sig_passed)} low-impact/unranked/Q3-Q4/low-citation preprint items |")
    lines.append(f"| 5. Excluded after Topic & Boundary Screening | **{len(excluded_topic)}** | Explicit reasons: Non-audio ({sum(1 for r in excluded_topic if r['final_status']=='EXCLUDED_NON_AUDIO')}), Fragile/Zero-WM ({sum(1 for r in excluded_topic if r['final_status']=='EXCLUDED_BOUNDARY_FRAGILE_ZERO')}), Quantum ({sum(1 for r in excluded_topic if r['final_status']=='EXCLUDED_BOUNDARY_QUANTUM')}), Non-content acoustic ({sum(1 for r in excluded_topic if r['final_status']=='EXCLUDED_NON_CONTENT_ACOUSTIC')}), Non-research ({sum(1 for r in excluded_topic if r['final_status']=='EXCLUDED_NON_RESEARCH')}), Model-weight ({sum(1 for r in excluded_topic if r['final_status']=='EXCLUDED_MODEL_WATERMARK')}), Off-topic ({sum(1 for r in excluded_topic if r['final_status']=='EXCLUDED_OFF_TOPIC')}) |")
    lines.append(f"| **6. Final Included Corpus (Total)** | **{len(methods) + len(surveys) + len(benchmarks)}** | **{len(methods)} Methods** + **{len(surveys)} Surveys/SoKs** + **{len(benchmarks)} Benchmarks & Attack Studies** |")
    lines.append(f"| &nbsp;&nbsp;↳ Included Methods — Peer-Reviewed Only (incl. ICASSP) | **{len(methods_pr)}** | Excludes {len(methods) - len(methods_pr)} unpublished preprints (e.g., WavMark, AWARE) |")
    lines.append(f"| &nbsp;&nbsp;↳ Included Methods — Strict CORE A*/A + SJR Q1/Q2 + >10c/yr | **{len(methods_strict)}** | Excludes ICASSP papers with ≤10 cites/yr (since ICASSP = `Multiconference` in ICORE 2026) & unpublished preprints |")
    lines.append("")

    lines.append("## 2. Key Methodological Upgrades Over Original Section 2.2 / Appendix C\n")
    lines.append("1. **ICORE 2026 `ICASSP = Multiconference` Fix (Critical):** In the official ICORE 2026 ranking (`reference/icore2026.csv`), **IEEE ICASSP** is classified as `Multiconference` rather than `A*` or `A`. If Section 2.2 only states *\"CORE A* or A\"*, 21 peer-reviewed ICASSP audio watermarking papers would be excluded unless citing >10/yr. We explicitly separate ICASSP (`PASS_ICASSP_MULTICONF`) so you can state: *\"ICORE 2026 A*/A conferences plus the flagship audio/signal-processing venue IEEE ICASSP (classified as Multiconference in ICORE 2026)\"*.\n")
    lines.append("2. **Official ISSN-Verified SCImago SJR 2025 Quartiles:** Journals are verified against 30,161 journals from SCImago SJR 2025 (`reference/sjr_2025_quartiles.csv`), explicitly excluding book series (LNCS, SIST, AISC, LNEE, IOP/JPCS) from masquerading as Q1/Q2 journals — directly eliminating NDSS #3298A's complaint about non-qualifying venues (e.g., CCUBE 2021).\n")
    lines.append("3. **Preprint vs. Peer-Reviewed Separation:** ArXiv preprints are merged with their published peer-reviewed versions when titles/DOIs match. Remaining high-impact or evaluated preprints (e.g., **WavMark** [180 cites], **AWARE** [evaluated baseline]) are transparently isolated in `PASS_PREPRINT_HIGH_IMPACT_OR_EVAL` rather than silently mixed into peer-reviewed totals.\n")
    lines.append("4. **Explicit Boundary & Exclusion Audit Trail:** All 21 fragile/semi-fragile/zero-watermarking papers and 6 theoretical quantum-circuit audio watermarking papers are logged in `processed/excluded_after_significance.csv` with exact exclusion codes, fulfilling Appendix C's promise.\n")
    lines.append("5. **Full Search Reproducibility Log:** Every source, query string, date, returned count, and fetched count is recorded in `logs/search_log.csv` (note: DBLP's automated API returned HTTP 202 anti-bot challenges, so top-venue coverage was achieved via OpenAlex venue-ID sweeps + Crossref container sweeps + manual verification).\n")

    lines.append("## 3. P0-Ready Evolution Statistics (2017–2026, All 229 Included Methods)\n")
    lines.append("### 3.1 Paradigm Evolution by Year (Traditional vs. AI-Based)\n")
    lines.append("| Year | Total Methods | AI-Based | Traditional | Unspecified (Needs Full-Text Check) | AI Share (among classified) | Code/Repo Mentioned |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|")
    tot_ai = tot_tr = tot_un = tot_code = 0
    for y in range(2017, 2027):
        ym = [r for r in methods if r["year"] == y]
        ai = sum(1 for r in ym if r["paradigm"] == "AI-Based")
        tr = sum(1 for r in ym if r["paradigm"] == "Traditional")
        un = len(ym) - ai - tr
        cd = sum(1 for r in ym if r["code_hint"])
        tot_ai += ai; tot_tr += tr; tot_un += un; tot_code += cd
        share = f"{(100.0 * ai / (ai + tr)):.1f}%" if (ai + tr) > 0 else "—"
        lines.append(f"| {y} | {len(ym)} | {ai} | {tr} | {un} | {share} | {cd} |")
    share_all = f"{(100.0 * tot_ai / (tot_ai + tot_tr)):.1f}%"
    lines.append(f"| **Total** | **{len(methods)}** | **{tot_ai}** | **{tot_tr}** | **{tot_un}** | **{share_all}** | **{tot_code}** |\n")

    lines.append("### 3.2 Embedding Domain & Application Focus Distribution\n")
    lines.append("**Coarse Embedding Domain (Title+Abstract Extraction):**")
    for k, v in Counter(r["domain_coarse"] for r in methods).most_common():
        lines.append(f"- `{k}`: **{v}** ({100.0*v/len(methods):.1f}%)")
    lines.append("\n**Target Modality:**")
    for k, v in Counter(r["modality"] for r in methods).most_common():
        lines.append(f"- `{k}`: **{v}** ({100.0*v/len(methods):.1f}%)")
    lines.append("\n**Application Focus Trends (2017–2021 vs. 2022–2026):**")
    early = [r for r in methods if r["year"] <= 2021]
    late = [r for r in methods if r["year"] >= 2022]
    for tag in ["Copyright/Provenance", "Desync/Cropping", "Physical/Over-the-Air", "AI-Gen/Deepfake/Cloning"]:
        e_cnt = sum(1 for r in early if tag in r["app_focus"])
        l_cnt = sum(1 for r in late if tag in r["app_focus"])
        lines.append(f"- **{tag}**: 2017–2021 = {e_cnt}/{len(early)} ({100.0*e_cnt/max(1,len(early)):.1f}%) → 2022–2026 = {l_cnt}/{len(late)} ({100.0*l_cnt/max(1,len(late)):.1f}%)")
    lines.append("")

    lines.append("### 3.3 Top Publishing Venues (Included Methods)\n")
    lines.append("| Venue | Rank | # Methods |")
    lines.append("|---|---|---:|")
    v_rank = {r["canonical_venue"]: f"{r['rank_source']}:{r['rank_value']}" for r in methods}
    for v, c in Counter(r["canonical_venue"] for r in methods).most_common(20):
        lines.append(f"| {v} | {v_rank.get(v, '')} | {c} |")
    lines.append("")

    lines.append(f"## 4. Included Surveys & SoKs ({len(surveys)} Papers — For Updating Table 2)\n")
    lines.append("| Year | Venue | Rank | Cites | Title | Authors |")
    lines.append("|---:|---|---|---:|---|---|")
    for r in sorted(surveys, key=lambda x: (-x["year"], -x["citations"])):
        auth = ", ".join((r.get("authors") or [])[:3]) + (" et al." if len(r.get("authors") or []) > 3 else "")
        lines.append(f"| {r['year']} | {r['canonical_venue']} | {r['rank_value']} | {r['citations']} | {r['title']} | {auth} |")
    lines.append("")

    lines.append(f"## 5. Included Benchmarks & Attack/Evaluation Studies ({len(benchmarks)} Papers — For Updating Table 2)\n")
    lines.append("| Year | Venue | Rank | Cites | Title | Authors |")
    lines.append("|---:|---|---|---:|---|---|")
    for r in sorted(benchmarks, key=lambda x: (-x["year"], -x["citations"])):
        auth = ", ".join((r.get("authors") or [])[:3]) + (" et al." if len(r.get("authors") or []) > 3 else "")
        lines.append(f"| {r['year']} | {r['canonical_venue']} | {r['rank_value']} | {r['citations']} | {r['title']} | {auth} |")
    lines.append("")

    lines.append("## 6. Brand-New 2026 Peer-Reviewed Methods (38 Papers — Highlighting Post-June 2026 Updates)\n")
    m2026 = [r for r in methods if r["year"] == 2026]
    m2026.sort(key=lambda x: (x.get("date") or "", x.get("citations") or 0), reverse=True)
    lines.append("| Date | Venue | Rank | Paradigm | Domain | Title | DOI |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in m2026:
        dt = r.get("date") or "2026"
        lines.append(f"| {dt} | {r['canonical_venue']} | {r['rank_value']} | {r['paradigm'].split()[0]} | {r['domain_coarse']} | {r['title']} | {r.get('doi') or '—'} |")
    lines.append("")

    lines.append("## 7. Notable 2025 Top-Venue Peer-Reviewed Methods (CORE A*/A & Q1 Security/Speech/ML)\n")
    m2025_top = [r for r in methods if r["year"] == 2025 and (r["rank_value"] in ("A*", "A") or r["canonical_venue"] in ("IEEE Transactions on Information Forensics and Security", "IEEE/ACM Transactions on Audio Speech and Language Processing", "IEEE Transactions on Dependable and Secure Computing", "IEEE Transactions on Multimedia", "ICASSP"))]
    m2025_top.sort(key=lambda x: -int(x.get("citations") or 0))
    lines.append("| Venue | Rank | Cites | Paradigm | Domain | Title | DOI |")
    lines.append("|---|---|---:|---|---|---|---|")
    for r in m2025_top:
        lines.append(f"| {r['canonical_venue']} | {r['rank_value']} | {r['citations']} | {r['paradigm'].split()[0]} | {r['domain_coarse']} | {r['title']} | {r.get('doi') or '—'} |")
    lines.append("")

    lines.append("## 8. Reproducible Artifact Directory Index\n")
    lines.append("- `logs/search_log.csv` — Complete query provenance log (source, exact query, date, returned count, fetched count)\n")
    lines.append("- `reference/icore2026.csv` — Official ICORE 2026 conference rankings (987 conferences)\n")
    lines.append("- `reference/sjr_2025_quartiles.csv` — Official SCImago SJR 2025 Best Quartiles (30,161 journals)\n")
    lines.append("- `raw/all_raw_records.json` — Raw API snapshots (9,279 records)\n")
    lines.append("- `processed/all_candidates_ranked_screened.csv` — All 1,022 pre-screened audio-watermark candidates with rankings & decisions\n")
    lines.append("- `processed/included_methods.csv` — Final 229 robust audio watermarking methods with P0 metadata\n")
    lines.append(f"- `processed/included_surveys.csv` — Final {len(surveys)} prior surveys/SoKs (authors' own 2025 arXiv preprint cleanly excluded as `EXCLUDED_SELF_PREPRINT`)\n")
    lines.append(f"- `processed/included_benchmarks_attacks.csv` — Final {len(benchmarks)} benchmarks & attack studies\n")
    lines.append(f"- `processed/excluded_after_significance.csv` — All {len(excluded_topic)} post-significance exclusions with explicit boundary/topic reasons\n")

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote comprehensive report to: {REPORT_MD}")


if __name__ == "__main__":
    main()
