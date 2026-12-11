"""Level 3, part 2: does the best model (Qwen3-0.6B + LoRA) rely on punctuation or word order?

Trains the Level 2 model again with exactly the Level 2 settings (its weights
were not saved), keeps the best validation epoch, and then scores that one
trained model on changed VALIDATION passages (test time only):

  full       the passage as written
  no_punct   punctuation replaced by spaces
  shuffled   the words in random order, punctuation still attached to its word
  punct_only every word replaced by "x"

The test set is not touched. Three seeds; for each seed a paired bootstrap
interval over prompts of the difference to the full text. Writes
results/level3_qwen_<variant>_seed<k>_val.json and results/level3_qwen_summary.json.

    python level3_qwen_name_that_llm.py            # T4 GPU, about 10 minutes per seed
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from bootstrap import bootstrap_ci
from level3_name_that_llm import VARIANTS, paired_diff_ci
from nll_data import lab_of, load_splits

p = argparse.ArgumentParser()
p.add_argument("--model-name", default="Qwen/Qwen3-0.6B-Base")
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
# the Level 2 settings; do not change them here
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--batch-size", type=int, default=8)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--weight-decay", type=float, default=0.01)
p.add_argument("--warmup", type=float, default=0.1)
p.add_argument("--max-len", type=int, default=384)
p.add_argument("--base-dtype", choices=["fp16", "fp32"], default="fp16")
p.add_argument("--lora-r", type=int, default=16)
p.add_argument("--lora-alpha", type=int, default=32)
p.add_argument("--lora-dropout", type=float, default=0.05)
args = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
use_amp = dev == "cuda"
splits = load_splits()
train, val = splits["train"], splits["val"]          # the test split is never used here
labels = sorted(train["model"].unique())
l2i = {l: i for i, l in enumerate(labels)}
y_tr = np.array([l2i[m] for m in train["model"]])
y_va = np.array([l2i[m] for m in val["model"]])
val_prompts = val["prompt_id"].to_numpy()

tok = AutoTokenizer.from_pretrained(args.model_name)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "right"
encode = lambda texts: tok(list(texts), truncation=True, max_length=args.max_len)
enc_train = encode(train["text"])
enc_val = {v: encode(val["text"].map(fn)) for v, fn in VARIANTS.items()}


def batch(enc, idx):
    feats = [{k: enc[k][i] for k in ("input_ids", "attention_mask")} for i in idx]
    return {k: v.to(dev) for k, v in tok.pad(feats, return_tensors="pt").items()}


@torch.no_grad()
def predict(net, enc):
    net.eval()
    n, out = len(enc["input_ids"]), []
    for i in range(0, n, 64):
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = net(**batch(enc, range(i, min(i + 64, n)))).logits
        out.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(out)


def train_model(seed):
    """Identical to run() in level2_qwen_name_that_llm.py."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(labels),
        torch_dtype=torch.float16 if use_amp and args.base_dtype == "fp16" else torch.float32)
    net.config.pad_token_id = tok.pad_token_id
    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=args.lora_r, lora_alpha=args.lora_alpha,
                      lora_dropout=args.lora_dropout,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    net = get_peft_model(net, lora)
    for prm in net.parameters():
        if prm.requires_grad:
            prm.data = prm.data.float()
    net.to(dev)
    trainable = [prm for prm in net.parameters() if prm.requires_grad]
    n_trainable = sum(prm.numel() for prm in trainable)
    n_total = sum(prm.numel() for prm in net.parameters())
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * ((len(y_tr) + args.batch_size - 1) // args.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(seed)
    best, best_state, best_epoch = -1, None, 0
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        net.train()
        order, total = rng.permutation(len(y_tr)), 0.0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = net(**batch(enc_train, idx), labels=torch.from_numpy(y_tr[idx]).to(dev)).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(idx)
        if not np.isfinite(total):
            raise SystemExit("Training loss is nan/inf (fp16 overflow). Rerun with --base-dtype fp32.")
        bal = balanced_accuracy_score(y_va, predict(net, enc_val["full"]))  # epoch chosen on the full text
        if bal > best:
            best, best_epoch = bal, ep
            best_state = {k: v.detach().cpu().clone() for k, v in net.named_parameters() if v.requires_grad}
        print(f"seed {seed} epoch {ep} train loss {total / len(y_tr):.3f} "
              f"val balanced acc {bal:.3f} ({time.time() - t0:.0f}s)", flush=True)
    net.load_state_dict(best_state, strict=False)
    return net, best_epoch, n_trainable, n_total


def metrics(pred):
    true_lab = np.array([lab_of(labels[i]) for i in y_va])
    pred_lab = np.array([lab_of(labels[i]) for i in pred])
    right_lab = true_lab == pred_lab
    return {
        "balanced_accuracy": balanced_accuracy_score(y_va, pred),
        "balanced_accuracy_ci95": bootstrap_ci(y_va, pred, val_prompts),
        "accuracy": accuracy_score(y_va, pred),
        "macro_f1": f1_score(y_va, pred, average="macro"),
        "lab_accuracy": float(right_lab.mean()),
        "model_given_right_lab": float((y_va[right_lab] == pred[right_lab]).mean()) if right_lab.any() else 0.0,
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_va, pred, labels=range(len(labels))).tolist(),
    }


os.makedirs("results", exist_ok=True)
rows = []
for seed in args.seeds:
    net, best_epoch, n_trainable, n_total = train_model(seed)
    preds = {v: predict(net, enc_val[v]) for v in VARIANTS}
    for v, pred in preds.items():
        m = metrics(pred)
        m["diff_to_full"] = paired_diff_ci(y_va, pred, preds["full"], val_prompts)
        m.update({"task": "name_that_llm", "level": 3, "model": args.model_name + " + LoRA",
                  "variant": v, "mode": "test_time", "split": "val", "seed": seed,
                  "best_epoch": best_epoch, "n": len(y_va), "n_trainable_params": n_trainable,
                  "n_params": n_total, "config": vars(args)})
        with open(f"results/level3_qwen_{v}_seed{seed}_val.json", "w") as f:
            json.dump(m, f, indent=2)
        d = m["diff_to_full"]
        rows.append({"variant": v, "seed": seed, "balanced_accuracy": m["balanced_accuracy"],
                     "lab_accuracy": m["lab_accuracy"], "diff_to_full": d["diff"]})
        print(f"seed {seed} {v:10s} val balanced acc {m['balanced_accuracy']:.3f}  lab {m['lab_accuracy']:.3f}  "
              f"diff to full {d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]", flush=True)
    del net
    if use_amp:
        torch.cuda.empty_cache()

summary = []
for v in VARIANTS:
    r = [x for x in rows if x["variant"] == v]
    s = {"variant": v, "seeds": args.seeds}
    for k in ["balanced_accuracy", "lab_accuracy", "diff_to_full"]:
        vals = [x[k] for x in r]
        s[k + "_mean"], s[k + "_std"] = float(np.mean(vals)), float(np.std(vals))
    summary.append(s)
    print(f"{v:10s} mean over seeds: balanced acc {s['balanced_accuracy_mean']:.3f} ± {s['balanced_accuracy_std']:.3f}  "
          f"diff to full {s['diff_to_full_mean']:+.3f} ± {s['diff_to_full_std']:.3f}")
with open("results/level3_qwen_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("wrote results/level3_qwen_summary.json")
