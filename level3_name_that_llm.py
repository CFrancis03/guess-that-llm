"""Level 3 for Name That LLM: is punctuation what gives a model away?

One model (the Level 0 pipeline: TF-IDF on character 2-5-grams + logistic
regression, C = 10), one split (nll_data.py), and one thing changed: what the
input text keeps.

  full       the passage as written (= Level 0)
  no_punct   every punctuation character replaced by a space; words kept
  punct_only every word replaced by "x"; punctuation and spacing kept
             ("Here, atomic lattices collapse." -> "x, x x x.")
  shuffled   the words of the passage in random order, punctuation still
             attached to its word (test time only: a check that this model
             cannot see word order, because its n-grams stay inside words)

Each variant is run two ways (as the proposal feedback asked):
  retrained  train, validation and test all use the variant
  test_time  trained on full text, evaluated on the variant (what the
             trained model relies on)

Level 0 is deterministic, so there are no seeds; the uncertainty is the 95%
bootstrap interval over prompts (bootstrap.py), and for each variant a paired
bootstrap interval of its difference to the full text (same resampled prompts
for both). Every setting is scored on validation and on test once. Writes results/level3_<variant>_<mode>_<split>.json
and results/level3_summary.json.

    python level3_name_that_llm.py
"""
import json
import os
import re
import zlib

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.pipeline import make_pipeline

from bootstrap import bootstrap_ci
from nll_data import lab_of, load_splits

PUNCT = re.compile(r"[^\w\s]")   # anything that is not a letter, digit, underscore or space
WORD = re.compile(r"\w+")



def shuffle_words(s):
    """Random word order; the order depends only on the passage, so it is reproducible."""
    words = s.split()
    np.random.default_rng(zlib.crc32(s.encode("utf-8"))).shuffle(words)
    return " ".join(words)


VARIANTS = {
    "full": lambda s: s,
    "no_punct": lambda s: re.sub(r"\s+", " ", PUNCT.sub(" ", s)).strip(),
    "punct_only": lambda s: WORD.sub("x", s),
    "shuffled": shuffle_words,
}


def make_model():
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
        LogisticRegression(C=10, max_iter=3000),
    )


def paired_diff_ci(y, pred_a, pred_b, prompt_ids, n_boot=1000, seed=0):
    """95% interval of balanced accuracy(a) - balanced accuracy(b), resampling prompts."""
    prompts = np.unique(prompt_ids)
    rows = {p: np.flatnonzero(prompt_ids == p) for p in prompts}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([rows[p] for p in rng.choice(prompts, len(prompts))])
        diffs.append(balanced_accuracy_score(y[idx], pred_a[idx]) - balanced_accuracy_score(y[idx], pred_b[idx]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float(balanced_accuracy_score(y, pred_a) - balanced_accuracy_score(y, pred_b)),
            "ci_low": float(lo), "ci_high": float(hi), "n_boot": n_boot, "unit": "prompt"}


def metrics(df, pred, labels):
    y = df["model"].to_numpy()
    true_lab = np.array([lab_of(m) for m in y])
    pred_lab = np.array([lab_of(m) for m in pred])
    right_lab = true_lab == pred_lab
    wrong = y != pred
    return {
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "balanced_accuracy_ci95": bootstrap_ci(y, pred, df["prompt_id"].to_numpy()),
        "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
        # share of passages whose predicted model is from the right lab
        "lab_accuracy": float(right_lab.mean()),
        # among passages with the right lab, share with the right model too
        "model_given_right_lab": float((y[right_lab] == pred[right_lab]).mean()),
        # among wrong predictions, share that name a sibling from the right lab
        "errors_within_lab": float((right_lab & wrong).sum() / max(wrong.sum(), 1)),
        "labels": labels,
        "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(),
    }


def main():
    splits = load_splits()
    labels = sorted(splits["train"]["model"].unique())
    os.makedirs("results", exist_ok=True)
    summary = []

    full_model = make_model().fit(splits["train"]["text"], splits["train"]["model"])
    full_pred = {k: full_model.predict(splits[k]["text"]) for k in ["val", "test"]}
    for variant, fn in VARIANTS.items():
        data = {k: v.assign(text=v["text"].map(fn)) for k, v in splits.items()}
        if variant == "shuffled":      # test time only
            modes = [("test_time", full_model)]
        else:
            retrained = full_model if variant == "full" else \
                make_model().fit(data["train"]["text"], data["train"]["model"])
            modes = [("retrained", retrained)] + ([] if variant == "full" else [("test_time", full_model)])
        for mode, model in modes:
            for split in ["val", "test"]:
                df = data[split]
                pred = model.predict(df["text"])
                m = metrics(df, pred, labels)
                # this setting minus the full text, same passages, same resampled prompts
                m["diff_to_full"] = paired_diff_ci(df["model"].to_numpy(), pred, full_pred[split],
                                                   df["prompt_id"].to_numpy())
                m["n_features"] = int(len(model.named_steps["tfidfvectorizer"].vocabulary_))
                m.update({"task": "name_that_llm", "level": 3, "variant": variant, "mode": mode,
                          "split": split, "n": len(df),
                          "model": "tfidf_char_wb_2-5_logreg_C10",
                          "example": data["val"]["text"].iloc[0][:160]})
                path = f"results/level3_{variant}_{mode}_{split}.json"
                with open(path, "w") as f:
                    json.dump(m, f, indent=2)
                ci = m["balanced_accuracy_ci95"]
                summary.append({k: m[k] for k in ["variant", "mode", "split", "balanced_accuracy",
                                                   "lab_accuracy", "model_given_right_lab",
                                                   "errors_within_lab", "macro_f1"]}
                               | {"ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                                  "diff_to_full": m["diff_to_full"]["diff"],
                                  "diff_ci_low": m["diff_to_full"]["ci_low"],
                                  "diff_ci_high": m["diff_to_full"]["ci_high"],
                                  "n_features": m["n_features"]})
                print(f"{variant:10s} {mode:9s} {split:4s} balanced acc {m['balanced_accuracy']:.3f} "
                      f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]  lab {m['lab_accuracy']:.3f}  "
                      f"model|lab {m['model_given_right_lab']:.3f}  diff to full {m['diff_to_full']['diff']:+.3f} "
                      f"[{m['diff_to_full']['ci_low']:+.3f}, {m['diff_to_full']['ci_high']:+.3f}]")
    with open("results/level3_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("wrote results/level3_summary.json")


if __name__ == "__main__":
    main()
