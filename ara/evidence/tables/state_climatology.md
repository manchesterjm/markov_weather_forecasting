# Figure 1 data: KCOS 9-state climatology, 1948-2020

- **Source**: Figure 1 (data values), §4 of paper.
- **Caption**: "Climatology of the nine-state regime over the 1948-2020 KCOS training window (n=6,758 classifiable days). Colorado Springs is markedly arid: 76.8% of days are dry. Warm-dry is the largest single state at 30%; warm-heavy is the rarest at 1.4%."
- **Extraction type**: raw_table

| State        | Count | Frequency (%) |
|--------------|------:|--------------:|
| cold-dry     | 1,284 |        19.00% |
| cold-light   |   493 |         7.30% |
| cold-heavy   |   339 |         5.02% |
| norm-dry     | 1,876 |        27.76% |
| norm-light   |   312 |         4.62% |
| norm-heavy   |   157 |         2.32% |
| warm-dry     | 2,031 |        30.06% |
| warm-light   |   174 |         2.58% |
| warm-heavy   |    91 |         1.35% |

**Aggregate statistics:**
- Total classifiable training days: 6,758
- Dry-tier total: 76.8% (cold-dry 19.00 + norm-dry 27.76 + warm-dry 30.06)
- Light-tier total: 14.5%
- Heavy-tier total: 8.7%
- Warm-tier total: 33.99%
- Normal-tier total: 34.70%
- Cold-tier total: 31.32%

The temperature tiers are nearly equal (close to 1/3 each) by construction of the DOY-relative tercile method. The precipitation tiers reflect KCOS's semi-arid climate; this baseline imbalance constrains both the achievable Brier score and top-1 accuracy.
