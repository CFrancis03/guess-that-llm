"""Write report/numbers.tex: every number the report prints, read from results/.

Run from the repository root:  python report/make_numbers.py
The report only uses these macros, so no result is typed by hand.
"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
from nll_data import lab_of  # noqa: E402

R = "results"
out = []


def load(path):
    return json.load(open(path))


def macro(name, value):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    out.append("\\newcommand{\\" + name + "}{" + str(value) + "}")


def f3(x):
    return f"{x:.3f}"


def pct(x):
    return f"{100 * x:.0f}\\%"


def tt(label):
    return "\\texttt{" + label + "}"


def thousands(n):
    return f"{n:,}".replace(",", "{,}")


def summed(ms):
    return ms[0]["labels"], np.sum([np.array(m["confusion_matrix"]) for m in ms], axis=0)


def within_lab_share(ms):
    labels, C = summed(ms)
    labs = [lab_of(l) for l in labels]
    wrong = C.sum() - np.trace(C)
    within = sum(C[i, j] for i in range(len(labels)) for j in range(len(labels)) if i != j and labs[i] == labs[j])
    return within / wrong


def seeds(prefix, split):
    files = sorted(glob.glob(f"{R}/{prefix}_seed[0-9]_{split}.json"))
    assert len(files) == 3, (prefix, split, files)
    return [load(f) for f in files]


# ---------------- Level 0 ----------------
for split, tag in [("val", "Val"), ("test", "Test")]:
    m = load(f"{R}/level0_name_that_llm_{split}.json")
    macro(f"LzBA{tag}", f3(m["balanced_accuracy"]))
    macro(f"LzLab{tag}", f3(m["lab_accuracy"]))
    macro(f"LzLabPct{tag}", pct(m["lab_accuracy"]))
    macro(f"LzFone{tag}", f3(m["macro_f1"]))
    macro(f"LzLow{tag}", f3(m["balanced_accuracy_ci95"]["ci_low"]))
    macro(f"LzHigh{tag}", f3(m["balanced_accuracy_ci95"]["ci_high"]))
    macro(f"LzWithin{tag}", pct(within_lab_share([m])))
    macro(f"{tag}Passages", str(m["n"]))

# ---------------- Levels 1 and 2 (three seeds) ----------------
models = {"Mlp": "level1_mlp", "Lstm": "level1_bilstm",
          "Qwen": "level2_Qwen3-0.6B-Base_final", "Distil": "level2_distilroberta-base_final"}
mean_ba = {}
for name, prefix in models.items():
    for split, tag in [("val", "Val"), ("test", "Test")]:
        ms = seeds(prefix, split)
        v = np.array([m["balanced_accuracy"] for m in ms])
        mean_ba[(name, split)] = v.mean()
        macro(f"{name}BA{tag}", f"{v.mean():.3f} $\\pm$ {v.std():.3f}")
        macro(f"{name}BAmean{tag}", f3(v.mean()))
        macro(f"{name}Lab{tag}", f3(np.mean([m["lab_accuracy"] for m in ms])))
        macro(f"{name}LabPct{tag}", pct(np.mean([m["lab_accuracy"] for m in ms])))
        macro(f"{name}Fone{tag}", f3(np.mean([m["macro_f1"] for m in ms])))
        macro(f"{name}Low{tag}", f3(np.mean([m["balanced_accuracy_ci95"]["ci_low"] for m in ms])))
        macro(f"{name}High{tag}", f3(np.mean([m["balanced_accuracy_ci95"]["ci_high"] for m in ms])))
        macro(f"{name}Within{tag}", pct(within_lab_share(ms)))
        macro(f"{name}Epochs{tag}", ", ".join(str(m["best_epoch"]) for m in ms))
    if ms[0].get("n_params"):
        macro(f"{name}Params", thousands(ms[0]["n_params"]))

# settings: fail loudly if the text of the report would no longer match the runs
cfg = lambda prefix: seeds(prefix, "val")[0]["config"]
c = cfg("level1_mlp")
assert (c["lr"], c["hidden"], c["max_features"], c["epochs"], c["batch_size"], c["dropout"], c["weight_decay"]) == (1e-3, 256, 50000, 30, 64, 0.5, 1e-2), c
c = cfg("level1_bilstm")
assert (c["lr"], c["hidden"], c["emb_dim"], c["epochs"], c["max_len"]) == (1e-3, 256, 100, 30, 300), c
c = cfg("level2_Qwen3-0.6B-Base_final")
assert (c["lr"], c["epochs"], c["batch_size"], c["max_len"], c["lora_r"], c["lora_alpha"], c["lora_dropout"], c["warmup"]) == (2e-4, 3, 8, 384, 16, 32, 0.05, 0.1), c
c = cfg("level2_distilroberta-base_final")
assert (c["lr"], c["epochs"], c["batch_size"], c["max_len"]) == (5e-5, 6, 16, 384), c

# validation-only side experiments (seed 0)
one = lambda name: f3(load(f"{R}/{name}_seed0_val.json")["balanced_accuracy"])
macro("MlpSeedZeroVal", one("level1_mlp"))
macro("MlpWideVal", one("level1_mlp_h512"))
macro("MlpSlowVal", one("level1_mlp_lr3e-4"))
macro("LstmSeedZeroVal", one("level1_bilstm"))
macro("LstmLongVal", one("level1_bilstm_e60"))
macro("LstmLongEpoch", load(f"{R}/level1_bilstm_e60_seed0_val.json")["best_epoch"])
macro("QwenCheckVal", one("level2_Qwen3-0.6B-Base"))
macro("DistilCheckVal", one("level2_distilroberta-base"))

# training curves of the MLP, seed 0
h = load(f"{R}/level1_mlp_seed0_val.json")["history"]
best_loss = min(h, key=lambda r: r["val_loss"])
macro("MlpCurveFinalTrain", f"{h[-1]['train_loss']:.2f}")
macro("MlpCurveBestLossEpoch", best_loss["epoch"])
macro("MlpCurveBestLoss", f"{best_loss['val_loss']:.2f}")
macro("MlpCurveFinalValLoss", f"{h[-1]['val_loss']:.2f}")
macro("MlpCurveKeptEpoch", load(f"{R}/level1_mlp_seed0_val.json")["best_epoch"])


def confusions(prefix, split, name):
    labels, C = summed(seeds(prefix, split))
    per = int(C[0].sum())
    pairs = sorted(((C[i, j], labels[i], labels[j]) for i in range(len(labels))
                    for j in range(len(labels)) if i != j), reverse=True)[:3]
    macro(f"{name}TopConf", "; ".join(f"{tt(a)} $\\rightarrow$ {tt(b)} ({int(n)} of {per})" for n, a, b in pairs))
    i = labels.index("claude-fable-5")
    macro(f"{name}FableToGlm", int(C[i, labels.index("glm-5.3")] + C[i, labels.index("glm-5.3-flash")]))
    macro(f"{name}PerModel", per)
    rec = np.diag(C) / C.sum(1)
    macro(f"{name}RecallMin", f"{rec.min():.2f}")
    macro(f"{name}RecallMinName", tt(labels[int(rec.argmin())]))
    macro(f"{name}RecallMax", f"{rec.max():.2f}")
    macro(f"{name}RecallMaxName", tt(labels[int(rec.argmax())]))


confusions("level1_mlp", "val", "MlpVal")
confusions("level2_Qwen3-0.6B-Base_final", "val", "QwenVal")

# differences quoted in the text
l0_v = load(f"{R}/level0_name_that_llm_val.json")["balanced_accuracy"]
l0_t = load(f"{R}/level0_name_that_llm_test.json")["balanced_accuracy"]
d = lambda a, b: f"{a - b:+.3f}"
macro("MlpOverLz", d(mean_ba[("Mlp", "val")], l0_v))
macro("QwenOverMlpVal", d(mean_ba[("Qwen", "val")], mean_ba[("Mlp", "val")]))
macro("QwenOverMlpTest", d(mean_ba[("Qwen", "test")], mean_ba[("Mlp", "test")]))
macro("QwenOverLzVal", d(mean_ba[("Qwen", "val")], l0_v))
macro("QwenOverLzTest", d(mean_ba[("Qwen", "test")], l0_t))

# ---------------- Level 3 ----------------
names = {("full", "retrained"): "Full", ("no_punct", "retrained"): "NoPunctRe",
         ("no_punct", "test_time"): "NoPunctTT", ("punct_only", "retrained"): "PunctRe",
         ("punct_only", "test_time"): "PunctTT", ("shuffled", "test_time"): "ShufTT"}


def within_lab_guess(m):
    """Model-given-right-lab score of a classifier that finds the same labs but guesses the model inside the lab."""
    labels, C = m["labels"], np.array(m["confusion_matrix"])
    labs = [lab_of(l) for l in labels]
    inlab = np.array([sum(C[i, j] for j in range(len(labels)) if labs[j] == labs[i]) for i in range(len(labels))])
    return sum(inlab[i] / labs.count(labs[i]) for i in range(len(labels))) / inlab.sum()


def fable_to_glm(m):
    labels, C = m["labels"], np.array(m["confusion_matrix"])
    i = labels.index("claude-fable-5")
    return int(C[i, labels.index("glm-5.3")] + C[i, labels.index("glm-5.3-flash")]), int(C[i].sum())


ba3 = {}
for (variant, mode), name in names.items():
    for split, tag in [("val", "Val"), ("test", "Test")]:
        m = load(f"{R}/level3_{variant}_{mode}_{split}.json")
        ci, dd = m["balanced_accuracy_ci95"], m["diff_to_full"]
        macro(f"Lt{name}BA{tag}", f3(m["balanced_accuracy"]))
        macro(f"Lt{name}CI{tag}", f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]")
        macro(f"Lt{name}Lab{tag}", f3(m["lab_accuracy"]))
        macro(f"Lt{name}LabPct{tag}", pct(m["lab_accuracy"]))
        macro(f"Lt{name}Given{tag}", f3(m["model_given_right_lab"]))
        macro(f"Lt{name}Within{tag}", f3(m["errors_within_lab"]))
        macro(f"Lt{name}Base{tag}", f"{within_lab_guess(m):.2f}")
        macro(f"Lt{name}FableGlm{tag}", fable_to_glm(m)[0])
        ba3[(name, split)] = m["balanced_accuracy"]
        macro(f"Lt{name}D{tag}", "--" if variant == "full" else f"${dd['diff']:+.3f}$")
        macro(f"Lt{name}DCI{tag}", "--" if variant == "full" else f"[${dd['ci_low']:+.3f}$, ${dd['ci_high']:+.3f}$]")
        if mode == "retrained" and split == "val":
            macro(f"Lt{name}Features", thousands(m["n_features"]))
macro("LtFablePassages", fable_to_glm(load(f"{R}/level3_full_retrained_val.json"))[1])
for split, tag in [("val", "Val"), ("test", "Test")]:
    macro(f"LtPunctOverGuess{tag}", f"{ba3[('PunctRe', split)] / (1 / 18):.1f}")
    macro(f"LtPunctShareOfFull{tag}", pct(ba3[("PunctRe", split)] / ba3[("Full", split)]))
    assert ba3[("ShufTT", split)] == ba3[("Full", split)], "shuffling words changed Level 0"
tt_punct = load(f"{R}/level3_punct_only_test_time_val.json")
Cp = np.array(tt_punct["confusion_matrix"]).sum(0)
macro("LtPunctTTTopModel", tt(tt_punct["labels"][int(Cp.argmax())]))
macro("LtPunctTTTopCount", int(Cp.max()))

# the Level 3 "full" run must be Level 0 again (REPORT_DRAFT=1 skips this for layout tests on fake data)
if not os.environ.get("REPORT_DRAFT"):
    assert abs(load(f"{R}/level3_full_retrained_val.json")["balanced_accuracy"] - l0_v) < 1e-9
    assert abs(load(f"{R}/level3_full_retrained_test.json")["balanced_accuracy"] - l0_t) < 1e-9

# ---------------- Level 3, part 2: Qwen at test time (validation only) ----------------
qnames = {"full": "Full", "no_punct": "NoPunct", "shuffled": "Shuf", "punct_only": "Punct"}
for variant, name in qnames.items():
    files = sorted(glob.glob(f"{R}/level3_qwen_{variant}_seed[0-9]_val.json"))
    assert len(files) == 3, files
    ms = [load(f) for f in files]
    assert all(m["split"] == "val" and m["mode"] == "test_time" for m in ms)
    v = np.array([m["balanced_accuracy"] for m in ms])
    dv = np.array([m["diff_to_full"]["diff"] for m in ms])
    macro(f"Lq{name}BA", f"{v.mean():.3f} $\\pm$ {v.std():.3f}")
    macro(f"Lq{name}BAmean", f3(v.mean()))
    macro(f"Lq{name}D", "--" if variant == "full" else f"${dv.mean():+.3f}$ $\\pm$ {dv.std():.3f}")
    macro(f"Lq{name}Dmean", "--" if variant == "full" else f"${dv.mean():+.3f}$")
    macro(f"Lq{name}Lab", f3(np.mean([m["lab_accuracy"] for m in ms])))
qfull = load(f"{R}/level3_qwen_full_seed0_val.json")
c = qfull["config"]
assert (c["lr"], c["epochs"], c["batch_size"], c["max_len"], c["lora_r"], c["lora_alpha"], c["lora_dropout"], c["warmup"]) == (2e-4, 3, 8, 384, 16, 32, 0.05, 0.1), c
macro("QwenTrainable", thousands(qfull["n_trainable_params"]))
macro("QwenTotal", thousands(qfull["n_params"]))
macro("QwenTrainablePct", f"{100 * qfull['n_trainable_params'] / qfull['n_params']:.1f}\\%")

# ---------------- data and punctuation statistics (train split) ----------------
ps = load(f"{R}/level3_punct_stats.json")
order = ["Anthropic", "OpenAI", "Google", "ZAI", "Moonshot AI", "Qwen"]
short = {"Anthropic": "Anth", "Google": "Goog", "OpenAI": "Oai", "ZAI": "Zai", "Moonshot AI": "Moon", "Qwen": "Qwn"}
n_models = {l: sum(1 for m in ps["by_model"] if lab_of(m) == l) for l in order}
per_split = load(f"{R}/level0_name_that_llm_val.json")["n"] // len(ps["by_model"])
rows = []
for l in order:
    s = ps["by_lab"][l]
    macro(f"Dash{short[l]}", pct(s["share_with_em_dash"]))
    macro(f"DashRate{short[l]}", f"{s['em_dash_per_100_words']:.2f}")
    macro(f"Curly{short[l]}", f"{s['curly_quote_per_100_words']:.2f}")
    rows.append(f"{l} & {n_models[l]} & {s['passages']} & {per_split * n_models[l]} & {per_split * n_models[l]} & "
                f"{100 * s['share_with_em_dash']:.0f}\\% & {s['em_dash_per_100_words']:.2f} & "
                f"{s['semicolon_per_100_words']:.2f} & {s['curly_quote_per_100_words']:.2f} \\\\")
macro("DataRows", " ".join(rows))   # body of the data table
macro("TrainPassages", thousands(sum(s["passages"] for s in ps["by_model"].values())))
macro("AllPassages", thousands(sum(s["passages"] for s in ps["by_model"].values())
                               + 2 * load(f"{R}/level0_name_that_llm_val.json")["n"]))
macro("WordsPerPassage", f"{np.mean([s['words_per_passage'] for s in ps['by_model'].values()]):.0f}")

open("report/numbers.tex", "w").write("% generated by report/make_numbers.py from results/ -- do not edit\n" + "\n".join(out) + "\n")
print(f"wrote report/numbers.tex ({len(out)} numbers)")
