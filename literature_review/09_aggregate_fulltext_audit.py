#!/usr/bin/env python3
"""
Aggregate all Stage-2 verified full-text audit JSONs (search_pipeline/fulltext_audit/verified/{UID}.json)
into:
  1. search_pipeline/fulltext_audit/fulltext_audit_table.csv (reproducible dataset)
  2. search_pipeline/fulltext_audit/summary_report.md (exact statistics across All / Traditional / Post-hoc AI / In-generation AI)
  3. Printed stdout summary for direct inspection and Table 3 / Section 4.3 update.
"""

import csv
import json
import os
import statistics
from collections import Counter

BASE_DIR = os.environ.get("SOK_LIT_DIR") or os.path.dirname(os.path.abspath(__file__))
CORPUS_PATH = os.path.join(BASE_DIR, "processed", "all_candidates_ranked_screened.json")
AUDIT_DIR = os.path.join(BASE_DIR, "fulltext_audit")
VER_DIR = os.path.join(AUDIT_DIR, "verified")
RAW_DIR = os.path.join(AUDIT_DIR, "raw")


def pct(n, d):
    return f"{n}/{d} ({100.0*n/d:.1f}%)" if d else "0/0 (0.0%)"


def main():
    with open(CORPUS_PATH, encoding="utf-8") as f:
        cands = json.load(f)
    meta = {r["uid"]: r for r in cands if r.get("sig_pass") and r.get("final_status") == "INCLUDED_METHOD"}

    ver_files = sorted(f for f in os.listdir(VER_DIR) if f.endswith(".json"))
    records = []
    for fn in ver_files:
        with open(os.path.join(VER_DIR, fn), encoding="utf-8") as f:
            rec = json.load(f)
        uid = rec["uid"]
        if uid in meta:
            rec["_title"] = meta[uid].get("title", "")
            rec["_year"] = meta[uid].get("year", "")
            rec["_venue"] = meta[uid].get("venue", "")
            rec["_doi"] = meta[uid].get("doi", "")
            rec["_corpus_paradigm"] = meta[uid].get("paradigm", "")
            rec["_corpus_domain"] = meta[uid].get("domain_coarse", "")
            records.append(rec)

    N = len(records)
    print(f"Loaded {N} / {len(meta)} verified full-text audit records ({100*N/len(meta):.1f}% of 195 corpus).")
    if N == 0:
        return

    # Save reproducible CSV
    csv_cols = [
        "uid", "_year", "_venue", "_doi", "_title", "paradigm", "target_modality",
        "dim1_domain", "dim1_transforms", "dim1_multi_transform",
        "dim2_payload_ecc", "dim2_payload_scrambling", "dim2_cryptographic_key",
        "dim2_temporal_granularity", "dim2_sync_mechanism",
        "dim3_band_coverage", "dim3_band_selection", "dim3_freq_range_reported", "dim3_psychoacoustic_masking",
        "dim4_embedder_type", "dim4_uses_inn", "dim4_distortion_layer", "dim4_distortion_layer_count",
        "dim5_eval_imperceptibility_metrics", "dim5_subjective_listening_test",
        "dim5_eval_robustness_metrics", "dim5_fpr_calibrated_eval",
        "dim5_eval_attacks_digital_dsp", "dim5_eval_attacks_desync", "dim5_eval_attacks_ai_neural",
        "dim5_eval_attacks_physical_real", "dim5_eval_attacks_simulated_rir", "dim5_eval_composite_attacks",
        "dim5_open_source_code", "dim5_code_url",
        "dim1_evidence", "dim2_evidence", "dim3_evidence", "dim4_evidence", "dim5_evidence_eval",
        "_stage2_corrections",
    ]
    csv_path = os.path.join(AUDIT_DIR, "fulltext_audit_table.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(csv_cols)
        for r in records:
            row = []
            for c in csv_cols:
                v = r.get(c, "")
                if isinstance(v, list):
                    v = "; ".join(str(x) for x in v)
                row.append(v)
            w.writerow(row)

    groups = {
        "All Verified": records,
        "Traditional": [r for r in records if r["paradigm"] == "Traditional"],
        "Post-hoc AI": [r for r in records if r["paradigm"] == "Post-hoc AI"],
        "In-generation AI": [r for r in records if r["paradigm"] == "In-generation AI"],
    }

    lines = [
        f"# Full-Text Verified Audit Summary ($N = {N} / 195$, {100*N/195:.1f}%)",
        "",
        "## Group Sizes",
    ]
    for g, sub in groups.items():
        lines.append(f"- **{g}**: {pct(len(sub), N)}")

    n_corr = sum(1 for r in records if r.get("_stage2_corrections"))
    tot_corr = sum(len(r.get("_stage2_corrections") or []) for r in records)
    lines.append(f"- **Stage-2 Verifier Corrections**: {n_corr}/{N} papers modified ({tot_corr} field-level fixes)")
    lines.append("")

    def section_counts(title, fn_counter):
        lines.append(f"## {title}")
        for g, sub in groups.items():
            if not sub:
                continue
            c = fn_counter(sub)
            items_s = ", ".join(f"{k}: {pct(v, len(sub))}" for k, v in c.most_common())
            lines.append(f"- **{g} (n={len(sub)})**: {items_s}")
        lines.append("")

    section_counts("Module 1: Representation Domain", lambda sub: Counter(r["dim1_domain"] for r in sub))
    section_counts(
        "Module 1b: Specific Transforms (multi-label)",
        lambda sub: Counter(t for r in sub for t in (r.get("dim1_transforms") or [])),
    )
    section_counts(
        "Module 1c: Multi-Transform Cascades",
        lambda sub: Counter({"Multi-transform (>=2)": sum(1 for r in sub if r.get("dim1_multi_transform"))}),
    )

    # Module 2
    lines.append("## Module 2: Redundancy & Synchronization")
    for g, sub in groups.items():
        if not sub:
            continue
        ecc = sum(1 for r in sub if r.get("dim2_payload_ecc"))
        scr = sum(1 for r in sub if r.get("dim2_payload_scrambling"))
        key = sum(1 for r in sub if r.get("dim2_cryptographic_key"))
        gran = Counter(r.get("dim2_temporal_granularity") for r in sub)
        sync = Counter(r.get("dim2_sync_mechanism") for r in sub)
        lines.append(
            f"- **{g} (n={len(sub)})**: ECC {pct(ecc, len(sub))}; Scrambling {pct(scr, len(sub))}; Keyed/Crypto {pct(key, len(sub))}"
        )
        lines.append("  - Granularity: " + ", ".join(f"{k}: {pct(v, len(sub))}" for k, v in gran.most_common()))
        lines.append("  - Sync: " + ", ".join(f"{k}: {pct(v, len(sub))}" for k, v in sync.most_common()))
    lines.append("")

    # Module 3
    lines.append("## Module 3: Spectral Allocation")
    for g, sub in groups.items():
        if not sub:
            continue
        cov = Counter(r.get("dim3_band_coverage") for r in sub)
        sel = Counter(r.get("dim3_band_selection") for r in sub)
        psy = sum(1 for r in sub if r.get("dim3_psychoacoustic_masking"))
        lines.append(f"- **{g} (n={len(sub)})**: Psychoacoustic masking {pct(psy, len(sub))}")
        lines.append("  - Coverage: " + ", ".join(f"{k}: {pct(v, len(sub))}" for k, v in cov.most_common()))
        lines.append("  - Selection: " + ", ".join(f"{k}: {pct(v, len(sub))}" for k, v in sel.most_common()))
    lines.append("")

    # Module 4
    lines.append("## Module 4: Embedder & Distortion Layer")
    for g, sub in groups.items():
        if not sub:
            continue
        emb = Counter(r.get("dim4_embedder_type") for r in sub)
        inn = sum(1 for r in sub if r.get("dim4_uses_inn"))
        dl = sum(1 for r in sub if r.get("dim4_distortion_layer"))
        dl_cnts = [r.get("dim4_distortion_layer_count", 0) for r in sub if r.get("dim4_distortion_layer") and r.get("dim4_distortion_layer_count", 0) > 0]
        dl_med = statistics.median(dl_cnts) if dl_cnts else 0
        dl_med_str = f"{dl_med:g}"
        dl_range = f" (enumerated attacks: min={min(dl_cnts)}, median={dl_med_str}, max={max(dl_cnts)})" if dl_cnts else ""
        lines.append(f"- **{g} (n={len(sub)})**: INN {pct(inn, len(sub))}; Distortion Layer {pct(dl, len(sub))}{dl_range}")
        lines.append("  - Embedder: " + ", ".join(f"{k}: {pct(v, len(sub))}" for k, v in emb.most_common()))
    lines.append("")

    # Module 5
    lines.append("## Module 5: Optimization & Evaluation Setup (Full-Text Ground Truth)")
    for g, sub in groups.items():
        if not sub:
            continue
        imp = Counter(m for r in sub for m in (r.get("dim5_eval_imperceptibility_metrics") or []))
        rob = Counter(m for r in sub for m in (r.get("dim5_eval_robustness_metrics") or []))
        subj = sum(1 for r in sub if r.get("dim5_subjective_listening_test"))
        fpr = sum(1 for r in sub if r.get("dim5_fpr_calibrated_eval"))
        dsp = sum(1 for r in sub if r.get("dim5_eval_attacks_digital_dsp"))
        desync = sum(1 for r in sub if r.get("dim5_eval_attacks_desync"))
        ai_att = sum(1 for r in sub if r.get("dim5_eval_attacks_ai_neural"))
        phys = sum(1 for r in sub if r.get("dim5_eval_attacks_physical_real"))
        rir = sum(1 for r in sub if r.get("dim5_eval_attacks_simulated_rir"))
        comp = sum(1 for r in sub if r.get("dim5_eval_composite_attacks"))
        code = sum(1 for r in sub if r.get("dim5_open_source_code"))
        lines.append(
            f"- **{g} (n={len(sub)})**: Subjective listening {pct(subj, len(sub))}; Watermark FPR/ROC/AUC {pct(fpr, len(sub))}; "
            f"Open-source code {pct(code, len(sub))}"
        )
        lines.append(
            f"  - Attacks evaluated: Digital DSP {pct(dsp, len(sub))}; Desync {pct(desync, len(sub))}; AI/Neural {pct(ai_att, len(sub))}; "
            f"Physical real over-the-air {pct(phys, len(sub))}; Simulated RIR {pct(rir, len(sub))}; Composite/Combined {pct(comp, len(sub))}"
        )
        lines.append("  - Imperceptibility metrics: " + ", ".join(f"{k}: {pct(v, len(sub))}" for k, v in imp.most_common()))
        lines.append("  - Robustness metrics: " + ", ".join(f"{k}: {pct(v, len(sub))}" for k, v in rob.most_common()))
    lines.append("")

    report = "\n".join(lines) + "\n"
    rep_path = os.path.join(AUDIT_DIR, "summary_report.md")
    with open(rep_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Wrote CSV ({csv_path}) and Summary ({rep_path})\n")
    print(report)


if __name__ == "__main__":
    main()
