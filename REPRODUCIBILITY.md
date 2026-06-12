# Reproducibility notes

- Subset sampling for VQA-RAD test and SLAKE test:
      random.seed(42); idxs = sorted(random.sample(range(len(test)), 280))
- VQA-RAD dev = first 350 items of the train split (deterministic, no sampling).
- Frozen thresholds (set on VQA-RAD dev, never changed afterwards):
      img_strong   = (consistency >= 0.6) & shift
      high_entropy = (n_distinct  >= 3)
- Sampling for entropy uses GenerationConfig(do_sample=True, temperature=1.0,
  top_p=0.95, top_k=50, num_return_sequences=10). Passing do_sample as a bare
  kwarg is silently ignored in transformers 5.x — verify sampled answers actually
  differ before trusting entropy numbers.
- Checkpoints (*_ckpt.json) make every run resumable; delete them to recompute.
