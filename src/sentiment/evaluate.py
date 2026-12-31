"""Pick settings on held-out training sentences, then score once on SST-2's official validation sentences."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .features import Features
from .groups import group_by_sentence
from .model import LogisticRegression, NaiveBayes

DATA = Path(os.environ.get("DATA_DIR", "data"))
SHRINK = (1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)


def load(split):
    t = pd.read_parquet(DATA / f"sst2_{split}.parquet")
    return t["sentence"].str.strip().tolist(), t["label"].to_numpy()


def interval(right, seed=0):
    rng = np.random.default_rng(seed)
    means = right[rng.integers(0, len(right), (2000, len(right)))].mean(1)
    return [round(float(v), 4) for v in np.percentile(means, (2.5, 97.5))]


def try_settings(texts, y, held):
    """Accuracy on the held-out part for each amount of shrinking."""
    f = Features().fit([t for t, h in zip(texts, held) if not h])
    X = f.transform(texts)
    return {s: float((LogisticRegression(s).fit(X[~held], y[~held]).predict(X[held]) == y[held]).mean()) for s in SHRINK}


def main():
    texts, y = load("train")
    test_texts, test_y = load("validation")
    group = np.array(group_by_sentence(texts))
    rng = np.random.default_rng(0)
    by_sentence = np.isin(group, rng.permutation(group.max() + 1)[: (group.max() + 1) // 10])
    at_random = rng.random(len(texts)) < 0.1
    tune = {"whole sentences held out": try_settings(texts, y, by_sentence), "random snippets held out": try_settings(texts, y, at_random)}
    shrink = max(tune["whole sentences held out"], key=tune["whole sentences held out"].get)

    report = {"snippets": len(texts), "sentences_found": int(group.max() + 1), "test_sentences": len(test_texts), "tuning": tune, "shrink": shrink, "test": {}}
    report["test"]["always say positive"] = {"accuracy": round(float(test_y.mean()), 4)}
    mistakes = {}
    for name, pairs, make in (("Naive Bayes, words", False, NaiveBayes), ("Naive Bayes, words and pairs", True, NaiveBayes),
                              ("logistic regression, words", False, lambda: LogisticRegression(shrink)),
                              ("logistic regression, words and pairs", True, lambda: LogisticRegression(shrink))):
        f = Features(pairs).fit(texts)
        X, start = f.transform(texts), time.time()
        model = make().fit(X, y)
        right = model.predict(f.transform(test_texts)) == test_y
        report["test"][name] = {"accuracy": round(float(right.mean()), 4), "interval": interval(right), "numbers_learned": len(f.names),
                                "train_seconds": round(time.time() - start, 1)}
        mistakes[name] = right
        print(name, report["test"][name], flush=True)
    names = np.array(f.names)
    order = np.argsort(model.w)
    report["strongest"] = {"positive": [[n, round(float(v), 2)] for n, v in zip(names[order[::-1][:15]], model.w[order[::-1][:15]])],
                           "negative": [[n, round(float(v), 2)] for n, v in zip(names[order[:15]], model.w[order[:15]])]}
    report["loss_history"] = [round(float(v), 4) for v in model.history[::25]]

    sizes, curve = [100, 300, 1000, 3000, 10_000, 30_000, len(texts)], {"Naive Bayes": [], "logistic regression": []}
    X, Xt = f.transform(texts), f.transform(test_texts)
    for n in sizes:
        got = {k: [] for k in curve}
        for repeat in range(5 if n < len(texts) else 1):
            pick = np.random.default_rng(repeat).permutation(len(texts))[:n]
            got["Naive Bayes"].append((NaiveBayes().fit(X[pick], y[pick]).predict(Xt) == test_y).mean())
            got["logistic regression"].append((LogisticRegression(shrink).fit(X[pick], y[pick]).predict(Xt) == test_y).mean())
        for k, v in got.items():
            curve[k].append([round(float(np.mean(v)), 4), round(float(np.min(v)), 4), round(float(np.max(v)), 4)])
    report["learning_curve"] = {"sizes": sizes, **curve}

    examples = ["a good film", "not a good film", "not bad at all", "it is hard to hate this film", "i wanted to love it", "the best thing about it is the ending credits"]
    Xe = f.transform(examples)
    report["examples"] = [{"text": t, "probability": round(float(p), 3), "parts": sorted(([names[j], round(float(model.w[j]), 2)] for j in Xe[i].indices), key=lambda r: -abs(r[1]))}
                          for i, (t, p) in enumerate(zip(examples, model.probability(Xe)))]
    p = model.probability(Xt)
    wrong = [i for i in np.argsort(-np.abs(p - 0.5)) if (p[i] > 0.5) != test_y[i]]
    report["confident_mistakes"] = [{"text": test_texts[i], "truth": int(test_y[i]), "probability": round(float(p[i]), 3)} for i in wrong[:12]]
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
