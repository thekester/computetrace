# Training Token Estimates from Weights Depend on the Calibration Window

[Read the paper](main.pdf) · [LaTeX source](main.tex) · [Generate the figures](figures.py)

This eight-page exploratory preprint accompanies ComputeTrace v0.4.0. It covers the completed TinyStories training histories and repetition experiments. The preregistered paired-grid cohort is separate. The title and figures describe results within the studied model family. The document has no conference affiliation or peer-review claim.

## From the paper to the measurements

| Location | Data and interpretation |
|---|---|
| Opening example | Filter [predictions](../results/temporal-generalization/predictions.csv) to checkpoint `e3c5fd70c0bfd9c45092`, protocol `diagnostic`, method `ridge`, signals `weights`. Compare `restricted` and `late`. |
| Figure 1 | [Membership](../results/temporal-generalization/membership.csv) for held-out `1m-seed101` and one reference trajectory, `1m-seed102`. The fitted model uses all four reference trajectories. |
| Table 1 and Section 3 | [Schedule](../configs/controlled-history.json), [run table](../results/controlled-history/run_summary.csv), [full-range results](../results/controlled-history/grid/summary.csv) and [nearest durations](../results/temporal-planning/nearest.csv). |
| Figure 2 and Tables 2–4 | [Predictions and fit coverage](../results/temporal-generalization/summary.csv), [paired uncertainty](../results/temporal-generalization/paired.csv), [seed deletions](../results/temporal-generalization/seed_deletions.csv) and [all-entry statistics](../results/temporal-representation/summary.csv). |
| Figure 3 and Section 6 | [Twenty endpoints](../results/repetition-extension/REPORT.md), [individual losses](../results/repetition-validation/losses.csv), [paired changes](../results/repetition-validation/pairs.csv) and [sensitivity to validation text](../results/repetition-validation/REPORT.md). |
| Bibliography | [Reading notes](../docs/campaign-evidence.md) and [source versions](../docs/research-sources.csv). The paper cites the subset used in the argument. |

## Build

From the repository root, use Python 3.11 or 3.12 and the locked environment. The figure script reads the released CSVs and writes three vector PDFs. No training data, model weights or network access are required after dependency installation.

```powershell
uv sync --locked
uv run --locked python paper/figures.py
uv run --locked pytest -q
Set-Location paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

The checked-in vector figures also allow a LaTeX-only build. Use a standard TeX installation with Latin Modern, Times-compatible fonts, geometry, amsmath, booktabs, graphicx, microtype, xcolor and hyperref. The bibliography is inline. Two passes resolve cross-references. The PDF links target the versioned release.

For an analysis replay, use the [temporal instructions](../docs/temporal-generalization.md#reproduction), [repetition checks](../results/repetition-extension/REPORT.md#checks-and-reproduction) and [validation replay](../results/repetition-validation/REPORT.md#reproduce). Use a fresh destination for each analysis.
