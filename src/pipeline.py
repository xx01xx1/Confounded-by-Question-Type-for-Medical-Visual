"""Core library: model loading, the two reliability signals, evaluation loop.

Frozen thresholds (fixed on VQA-RAD dev, never re-tuned afterwards):
    img_strong   = (consistency >= 0.6) & shift
    high_entropy = (n_distinct  >= 3)

Environment (versions we actually ran on):
    transformers 5.11.0 | pillow 11.3.0 | torch+CUDA (T4) | Qwen2-VL-2B-Instruct
"""
import re, json, os
from collections import Counter
import torch
import pandas as pd
from PIL import Image
from transformers import (Qwen2VLForConditionalGeneration, AutoProcessor,
                          GenerationConfig)
from qwen_vl_utils import process_vision_info

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"

def load_model():
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="auto")
    return model, processor

def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()

def match_strict(pred, gt):
    """Closed (yes/no): strict. Open: exact normalized match."""
    p, g = norm(pred), norm(gt)
    if g in ("yes", "no"):
        return p == g or p.split(" ")[0] == g
    return p == g

def qtype_of(answer):
    """Question-type rule, identical across VQA-RAD and SLAKE for comparability:
    yes/no -> closed, everything else -> open.
    NOTE on SLAKE: its non-yes/no answers are mostly single words ('CT','Lung').
    We deliberately keep the SAME rule as VQA-RAD so the two datasets use one ruler;
    the consequence (SLAKE 'open' questions are easier) is reported, not hidden."""
    return "closed" if norm(answer) in ("yes", "no") else "open"

def ask(model, processor, question, image):
    """Greedy decode -> single committed answer."""
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": question + " Answer briefly."}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    img_in, vid_in = process_vision_info(msgs)
    inputs = processor(text=[text], images=img_in, videos=vid_in,
                       padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

def ask_sampled(model, processor, question, image, k=10, temperature=1.0):
    """Sample k answers. MUST use GenerationConfig + num_return_sequences;
    passing do_sample=True as a bare kwarg was silently ignored in transformers 5.x
    (produced identical greedy outputs). This bug, if uncaught, fabricates a fake
    'model is perfectly certain' result -- verify sampling is live before trusting it."""
    gc = GenerationConfig(do_sample=True, temperature=temperature, top_p=0.95,
                          top_k=50, max_new_tokens=64, num_return_sequences=k)
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": question + " Answer briefly."}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    img_in, vid_in = process_vision_info(msgs)
    inputs = processor(text=[text], images=img_in, videos=vid_in,
                       padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, generation_config=gc)
    plen = inputs.input_ids.shape[1]
    return [processor.decode(o[plen:], skip_special_tokens=True).strip() for o in out]

def majority(answers):
    c = Counter(norm(a) for a in answers)
    top, cnt = c.most_common(1)[0]
    return top, cnt / len(answers)

# Frozen thresholds
TH_CONSISTENCY = 0.6
TH_NDISTINCT = 3

def run_eval(model, processor, items, idxs, ckpt, out_csv, k=10):
    """Evaluate items[idxs]; checkpoint every 25 (resumable); write out_csv."""
    done = {}
    if os.path.exists(ckpt):
        done = {r["i"]: r for r in json.load(open(ckpt))}
        print(f"resuming: {len(done)} done")
    for n, i in enumerate(idxs):
        if i in done:
            continue
        ex = items[i]; real = ex["image"]
        blank = Image.new("RGB", real.size, (0, 0, 0))
        g_real = ask(model, processor, ex["question"], real)
        g_blank = ask(model, processor, ex["question"], blank)
        samples = ask_sampled(model, processor, ex["question"], real, k=k)
        _, cons = majority(samples)
        done[i] = {"i": i, "q": ex["question"], "gt": ex["answer"], "pred": g_real,
                   "correct": bool(match_strict(g_real, ex["answer"])),
                   "qtype": qtype_of(ex["answer"]),
                   "shift": g_real.strip().lower() != g_blank.strip().lower(),
                   "consistency": round(cons, 2),
                   "n_distinct": len(set(norm(a) for a in samples))}
        if (n + 1) % 25 == 0:
            json.dump(list(done.values()), open(ckpt, "w"))
            print(f"... {n+1}/{len(idxs)} done (saved)")
    json.dump(list(done.values()), open(ckpt, "w"))
    df = pd.DataFrame(sorted(done.values(), key=lambda r: r["i"]))
    df["img_strong"] = (df["consistency"] >= TH_CONSISTENCY) & df["shift"]
    df["high_entropy"] = df["n_distinct"] >= TH_NDISTINCT
    df.to_csv(out_csv, index=False)
    return df
