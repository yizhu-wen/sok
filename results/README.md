# Results

The full robustness matrix of the paper is `../accuracy.xlsx` (131 reported
attack settings across 5,865 evaluation cells, plus the quality sheets). This folder holds the
raw outputs behind the parts of that workbook that were added for the final
version, and is the default output root for re-runs.

| Folder | Content | Produced by |
| --- | --- | --- |
| `ai_induced_missing_complete/` | RobustDNN and AWARE under all 12 AI-induced attacks: per-clip decode / ViSQOL / SECS CSVs, summary JSON, rows merged into `accuracy.xlsx`, embedding latency, run report | `scripts/ai_induced/` |
| `ai_induced_missing_complete_aware2k_backup/` | Superseded AWARE run with a 2,000-clip fine-tuning subset, kept for the comparison in the run report | `scripts/ai_induced/` |
| `timing_10models/` | Single-process embed / decode latency of all 10 baselines on 39 LJSpeech clips (Appendix E, Table 11) | `scripts/timing_10models/` |
| `benchmark/` | Per-dataset JSON written by `run_benchmarks.sh` (created on first run) | `scripts/13_large_*.py` |

Results of the composite-attack and ablation experiments live next to their
code in `../composite_ablation/results/`; the literature audit outputs are in
`../literature_review/fulltext_audit/`.

Paths recorded inside the CSVs and logs are relative to the repository root.
