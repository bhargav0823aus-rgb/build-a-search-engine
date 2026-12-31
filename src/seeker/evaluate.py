"""Score the rankings on SciFact: scientific claims, and the papers that experts matched to them."""
import csv
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from .index import Index

DATA = Path(os.environ.get("DATA_DIR", "data"))
EXAMPLE = "922"  # a claim that is easy to follow without knowing biology. It is used to show how a score is made up


def load():
    corpus, queries = (pd.read_parquet(DATA / f"scifact_{n}.parquet") for n in ("corpus", "queries"))
    docs = {str(r["_id"]): f"{r['title']} {r['text']}" for _, r in corpus.iterrows()}
    texts = dict(zip(queries["_id"].astype(str), queries["text"]))
    answers = {}
    for split in ("train", "test"):
        table = defaultdict(set)
        with open(DATA / f"scifact_{split}.tsv", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if int(r["score"]) > 0:
                    table[r["query-id"]].add(r["corpus-id"])
        answers[split] = dict(table)
    return docs, texts, answers


def ndcg(ranked, right, k=10):
    """1 when every right answer is at the top. Answers lower down count for less."""
    gain = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in right)
    return gain / sum(1 / math.log2(i + 2) for i in range(min(k, len(right))))


def score(search, texts, answers):
    rows = []
    for q, right in answers.items():
        ranked = [d for d, _ in search(texts[q])[:100]]
        rows.append((ndcg(ranked, right), float(ranked[0] in right) if ranked else 0.0, len(right & set(ranked[:10])) / len(right)))
    return {k: round(sum(col) / len(rows), 4) for k, col in zip(("ndcg@10", "first_result_right", "recall@10"), zip(*rows))}


def gap(a, b, rounds=10_000):
    """Average difference between two methods on the same searches, with a 95% interval: how much would it change with other searches?"""
    d, rng = np.array(a) - np.array(b), np.random.default_rng(0)
    means = d[rng.integers(0, len(d), (rounds, len(d)))].mean(1)
    return [round(float(v), 4) for v in (d.mean(), *np.percentile(means, (2.5, 97.5)))]


def main():
    docs, texts, answers = load()
    t = time.time()
    index = Index(docs)
    build = time.time() - t
    grid = {(k1, b): score(lambda q: index.bm25(q, k1, b), texts, answers["train"])["ndcg@10"]
            for k1 in (0.6, 0.9, 1.2, 1.6, 2.0) for b in (0.3, 0.5, 0.75, 0.9)}
    k1, b = max(grid, key=grid.get)
    methods = {"count shared words": index.count_overlap, "TF-IDF": index.tfidf, "BM25, usual settings": index.bm25,
               f"BM25, tuned (k1={k1}, b={b})": lambda q: index.bm25(q, k1, b)}
    test = answers["test"]
    t = time.time()
    for q in test:
        index.bm25(texts[q])
    speed = (time.time() - t) / len(test) * 1000
    each = lambda f: [ndcg([d for d, _ in f(texts[q])[:100]], right) for q, right in test.items()]
    report = {"documents": len(docs), "test_queries": len(test), "distinct_words": len(index.postings), "build_seconds": round(build, 1),
              "ms_per_query": round(speed, 2), "test": {n: score(f, texts, test) for n, f in methods.items()},
              "bm25_minus_tfidf": gap(each(index.bm25), each(index.tfidf)),
              "tuning_on_train": {f"k1={k}, b={v}": s for (k, v), s in grid.items()}}
    best_two = [d for d, _ in index.bm25(texts[EXAMPLE])[:2]]
    report["why"] = {"claim": texts[EXAMPLE], "papers": [{"title": docs[d].split(". ")[0], "is_right": d in test[EXAMPLE],
                                                          "points": index.explain(texts[EXAMPLE], d)} for d in best_two]}
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "tuning_on_train"}, indent=2))
    misses = [(texts[q], docs[index.bm25(texts[q])[0][0]][:90], docs[next(iter(r))][:90]) for q, r in test.items()
              if not r & {d for d, _ in index.bm25(texts[q])[:50]}]
    print(len(misses), "queries miss in the top 50")
    for m in misses[:5]:
        print(m)


if __name__ == "__main__":
    main()
