# Research Log

Chronological record of research decisions and actions. Append-only.

| # | Date | Type | Summary |
|---|------|------|---------|
| 1 | 2026-10-26 | bootstrap | User: the PII-redact log-triage direction was a mistake (delete everything), the existing image SD-GMM system is wrong and may be fully replaced, no Docker. Actions: cancelled the PII literature agents, dropped the PII init commit, removed the image pipeline (old history: .git/pre-rewrite-backup.bundle). New direction chosen to fit the graded requirements (real domain data with missing values/noise, >=2 DM technique groups, real-world constraints): Low Carbon London smart meters, 2013, sparse dictionary atoms of daily load shapes + GMM segmentation + ACORN classification + association rules. Kaggle mirror lists 10.3 GB uncompressed; the raw half-hourly blocks (with "Null" readings, off-grid timestamps, partial days) are used instead of the pre-pivoted hhblock files, which already drop partial days. Literature survey delegated (LitSmartMeter). |
| 2 | 2026-10-26 | protocol | Locked E1-E5 protocols before any result. Preprocessing re-indexes readings by local Europe/London time (raw stamps are GMT, end of half-hour per the UKDS guide; otherwise summer behaviour shifts by 1 h and fakes season effects) and drops the two clock-change days. |
| 3 | 2026-10-26 | protocol amendment | User: the dataset is too big, use a subset. Before any result: kept every 4th raw block (0, 4, ..., 108 = 28 of 112, ~25% of households), deleted the other 84 blocks and the hhblock sample (raw cache 7.9 GB -> 1.9 GB). Cost: ~3x fewer test households, so E3/E4 confidence intervals widen (~+-0.05 balanced accuracy); H3b (2-point margin) may end inconclusive. |
