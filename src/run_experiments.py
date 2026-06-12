"""Run all three evaluations: VQA-RAD dev (350), VQA-RAD test (280), SLAKE (280).

Sampling for test/SLAKE subsets is fixed by random.seed(42) for reproducibility.
Thresholds are frozen in pipeline.py and NOT re-tuned per dataset.
"""
import random
from datasets import load_dataset
from pipeline import load_model, run_eval

def report(df, name):
    print(f"\n[{name}] N={len(df)} | accuracy={df['correct'].mean():.2%}")
    print(df.groupby("qtype")["correct"].agg(["mean", "count"]))
    for sig in ["img_strong", "high_entropy"]:
        print(f"\n-- {sig}: predictive power after controlling for question type --")
        print(df.groupby(["qtype", sig])["correct"].agg(["mean", "count"]))

def main():
    model, processor = load_model()

    ds = load_dataset("flaviagiammarino/vqa-rad")
    dev = run_eval(model, processor, ds["train"], list(range(350)),
                   "dev350_ckpt.json", "results/dev350.csv")
    report(dev, "VQA-RAD dev")

    random.seed(42)
    test_idx = sorted(random.sample(range(len(ds["test"])), 280))
    test = run_eval(model, processor, ds["test"], test_idx,
                    "test280_ckpt.json", "results/test280.csv")
    report(test, "VQA-RAD test")

    slake = load_dataset("mdwiratathya/SLAKE-vqa-english")
    random.seed(42)
    slake_idx = sorted(random.sample(range(len(slake["test"])), 280))
    sl = run_eval(model, processor, slake["test"], slake_idx,
                  "slake280_ckpt.json", "results/slake280.csv")
    report(sl, "SLAKE")

if __name__ == "__main__":
    main()
