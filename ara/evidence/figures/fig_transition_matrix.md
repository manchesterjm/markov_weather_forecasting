# Figure 2: Markov transition matrix heatmap

- **Source**: Figure 2, §5.1 of paper.
- **Caption**: "Estimated 9x9 transition matrix M (Laplace-smoothed) on KCOS 1948-2020. Rows are conditioned states; columns are next-day states. Heavy-precipitation rows show strong return-to-dry transitions; warm-dry has the largest self-persistence (0.57)."
- **Axes**: X = next-day state s_{t+1}, Y = current-day state s_t. Color = transition probability M_ij ∈ [0, 0.6].
- **Source data file**: see `evidence/tables/transition_matrix.md`.

The figure visualizes the 9x9 matrix from `tables/transition_matrix.md` as a viridis-colormap heatmap with cell values overlaid. Cells with M_ij < 0.3 use white text; M_ij ≥ 0.3 use black text for readability. The matrix is row-stochastic.

Visual summary of structure:
- Diagonal-heavy in the dry tiers (cold-dry, norm-dry, warm-dry) — those states persist.
- Strong off-diagonal arrows from heavy-precipitation rows back to dry states (storms clear out within a day).
- Sparse mass in cold-tier columns from warm-tier rows and vice versa, reflecting the ~7% of transitions that cross temperature tiers.
