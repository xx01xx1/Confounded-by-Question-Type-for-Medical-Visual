# Reliability Signals for Medical VQA: A Cross-Dataset Study

Code and results for an empirical study of two answer-reliability signals in
medical visual question answering (VQA), using an open vision-language model
(Qwen2-VL-2B-Instruct) on **VQA-RAD** and **SLAKE**.

## What this study finds

We compare two signals that aim to flag when a model's answer is unreliable,
**always controlling for question type** (closed yes/no vs open), since question
type is a strong confounder of accuracy.

- **Semantic entropy** (diversity of sampled answers): within each question type,
  low entropy → higher accuracy, **consistently across all three dataset splits**.
  A stable reliability signal.
- **Counterfactual signal** (does the answer change when the image is replaced by a
  blank one?): predictive on **open** questions across datasets, but **weak/unstable
  on VQA-RAD closed questions**; its strength also varies with the dataset (it is
  stronger on SLAKE, which has a higher image-removal answer-shift rate).

**Takeaway:** entropy is the more robust reliability signal; the counterfactual
signal carries real information but is not reliably transferable across question
types and datasets. See `figures/fig_core.png` and `results/summary_table.csv`.

## Honest scope & limitations

This is a **small-scale, single-model** study. Read the numbers with that in mind.

- **One model only:** Qwen2-VL-2B-Instruct. Findings may not transfer to other
  models/scales (untested).
- **Subset sizes:** VQA-RAD dev = first 350 train items (used to set thresholds and
  observe phenomena); VQA-RAD test = 280 random test items; SLAKE = 280 random test
  items. Not the full splits.
- **Question-type rule:** yes/no = closed, else = open. Applied **identically** to
  both datasets for comparability. Consequence: SLAKE "open" questions (often single
  words like "CT", "Lung") are easier than VQA-RAD's; reported, not hidden.
- **Thresholds frozen on dev:** `img_strong = consistency>=0.6 & shift`,
  `high_entropy = n_distinct>=3`. Never re-tuned on test or on SLAKE.
- **Small cells:** some stratified cells have few samples (e.g. SLAKE high-entropy
  closed n=2). Do not over-read those.
- **Answer matching** is lexical (normalized exact / yes-no); it can mis-score
  paraphrases on open questions.

## Reproduce

Requires a GPU (Colab/Kaggle T4 is enough). Internet must be ON (Kaggle).

```bash
# 1. In a notebook cell (note the leading !), then RESTART the session:
!bash setup_colab.sh          # installs pinned deps incl. pillow<12

# 2. After restart, run the full pipeline (≈60 min/dataset on T4):
cd src && python run_experiments.py     # writes results/*.csv

# 3. Analysis + figure (no GPU needed):
python analyze.py                        # writes figures/fig_core.png, results/summary_table.csv
```

The `results/*.csv` shipped in this repo are the actual outputs from our runs, so
you can reproduce the figure immediately with step 3 alone.

> NOTE: `src/` was refactored from the original notebook into modules. We recommend
> a quick `--subset` smoke run on GPU to confirm the refactored code runs end-to-end
> before relying on it.

## Files

```
src/pipeline.py          model, signals, frozen thresholds, eval loop (+ resumable checkpoints)
src/run_experiments.py   runs VQA-RAD dev/test + SLAKE
src/analyze.py           cross-dataset analysis + core figure
results/*.csv            per-item predictions + summary table (our real runs)
figures/fig_core.png     main figure (2 signals x 3 datasets, stratified by question type)
requirements.txt         pinned environment (pillow<12 is required)
```

## Environment actually used

transformers 5.11.0 · pillow 11.3.0 · Qwen2-VL-2B-Instruct · single T4 GPU.

## Data

- VQA-RAD: `flaviagiammarino/vqa-rad` (HuggingFace)
- SLAKE (English): `mdwiratathya/SLAKE-vqa-english` (HuggingFace)

Please cite the original VQA-RAD and SLAKE papers if you use these datasets.
