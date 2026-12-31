# Empirical inputs

Both snapshots came from the supplied local archive on 2026-12-31. Row counts exclude headers. The archive does not give an upstream download date or revision ID. The checksums identify the precise exports used here.

| File | Source and vintage | Rows | Columns |
|---|---|---:|---:|
| sipp1991_401k.csv | Exact copy of `/tmp/sota-data/sipp1991_401k.csv`, Chernozhukov–Hansen 401(k) sample from the 1991 US Survey of Income and Program Participation | 9,915 | 14 |
| ff49_daily_2000_2026.csv.gz | `/tmp/sota-data/ff49_daily_2000_2026.csv`, Kenneth R. French Data Library, 49 industry portfolios, daily decimal returns, 2000-01-03 through 2026-10-30. Compressed using `gzip -nc` without CSV changes | 6,748 | 50 |

The SIPP fields include net financial assets (`net_tfa`, dollars), eligibility (`e401`) and participation (`p401`). The daily panel has a YYYYMMDD date followed by 49 industries in source order. Neither numeric export contains missing cells. No replicated rows or simulated returns enter the panel. The benchmark converts decimal returns to percentage points and uses the first 21 trading days for lag history.

## SHA-256

```text
d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4  sipp1991_401k.csv
4b5dd7b4c462be3d6f3131b9f1a3b4563fd28957fe627153d5fbd0730b926d33  ff49_daily_2000_2026.csv.gz
b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951  ff49_daily_2000_2026.csv
```
