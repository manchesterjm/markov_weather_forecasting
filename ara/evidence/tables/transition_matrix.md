# Figure 2 data: Markov transition matrix M

- **Source**: Figure 2 in paper, §5.1.
- **Caption**: "Estimated 9x9 transition matrix M (Laplace-smoothed) on KCOS 1948-2020. Rows are conditioned states; columns are next-day states."
- **Extraction type**: raw_table
- **Estimation**: Laplace-smoothed maximum likelihood with α = 0.5 over 6,755 contiguous training day-pairs.

Row = from state (s_t), column = to state (s_{t+1}).

|             | cold-dry | cold-light | cold-heavy | norm-dry | norm-light | norm-heavy | warm-dry | warm-light | warm-heavy |
|-------------|---------:|-----------:|-----------:|---------:|-----------:|-----------:|---------:|-----------:|-----------:|
| cold-dry    |    0.386 |      0.080 |      0.034 |    0.378 |      0.028 |      0.008 |    0.083 |      0.003 |      0.001 |
| cold-light  |    0.477 |      0.178 |      0.108 |    0.160 |      0.031 |      0.017 |    0.023 |      0.005 |      0.001 |
| cold-heavy  |    0.432 |      0.217 |      0.231 |    0.077 |      0.025 |      0.004 |    0.001 |      0.010 |      0.001 |
| norm-dry    |    0.120 |      0.058 |      0.027 |    0.374 |      0.043 |      0.018 |    0.338 |      0.013 |      0.009 |
| norm-light  |    0.156 |      0.106 |      0.106 |    0.324 |      0.115 |      0.058 |    0.081 |      0.033 |      0.021 |
| norm-heavy  |    0.102 |      0.146 |      0.170 |    0.207 |      0.096 |      0.133 |    0.096 |      0.034 |      0.015 |
| warm-dry    |    0.047 |      0.025 |      0.017 |    0.196 |      0.048 |      0.019 |    0.572 |      0.051 |      0.024 |
| warm-light  |    0.081 |      0.042 |      0.053 |    0.154 |      0.087 |      0.092 |    0.305 |      0.115 |      0.070 |
| warm-heavy  |    0.026 |      0.058 |      0.120 |    0.215 |      0.120 |      0.120 |    0.225 |      0.058 |      0.058 |

**Selected observations:**
- Largest self-persistence: warm-dry → warm-dry (0.572).
- Strongest off-diagonal "storm clearance": cold-heavy → cold-dry (0.432).
- norm-dry → warm-dry (0.338) and warm-dry → norm-dry (0.196) are notable cross-tier shifts.
- Total mass on each row sums to 1.000 (row-stochastic) modulo rounding.
