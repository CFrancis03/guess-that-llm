"""Level 3 data check: how often does each model use each punctuation mark?

Counts on the TRAIN split only (no peeking at validation or test). Writes
results/level3_punct_stats.json with, per model and per lab: passages,
mean words per passage, share of passages with at least one em dash (—),
and marks per 100 words for — ; : , ( ! ? " ’ and the en dash (–).

    python level3_punct_stats.py
"""
import json
import os
import re

import pandas as pd

from nll_data import load_splits

MARKS = {"em_dash": "—", "en_dash": "–", "semicolon": ";", "colon": ":", "comma": ",",
         "paren": "(", "exclaim": "!", "question": "?", "dquote": '"', "curly_quote": "’"}


def stats(df):
    words = df["text"].map(lambda s: len(re.findall(r"\w+", s)))
    out = {"passages": int(len(df)), "words_per_passage": round(float(words.mean()), 1),
           "share_with_em_dash": round(float(df["text"].str.contains("—").mean()), 3)}
    for name, ch in MARKS.items():
        out[f"{name}_per_100_words"] = round(float(df["text"].str.count(re.escape(ch)).sum() / words.sum() * 100), 3)
    return out


def main():
    train = load_splits()["train"]
    result = {"split": "train",
              "by_model": {m: stats(g) for m, g in train.groupby("model")},
              "by_lab": {l: stats(g) for l, g in train.groupby("lab")}}
    os.makedirs("results", exist_ok=True)
    with open("results/level3_punct_stats.json", "w") as f:
        json.dump(result, f, indent=2)
    show = pd.DataFrame(result["by_model"]).T[["share_with_em_dash", "em_dash_per_100_words",
                                               "semicolon_per_100_words", "comma_per_100_words",
                                               "words_per_passage"]]
    print(show.sort_values("share_with_em_dash", ascending=False).to_string())
    print("wrote results/level3_punct_stats.json")


if __name__ == "__main__":
    main()
