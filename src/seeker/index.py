"""An inverted index: for every word, the list of documents it appears in and where.

It works like the index at the back of a book. To answer a query we only look up its words,
and never read the documents again.
"""
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache

from .stemmer import stem

STOP = frozenset("a an and are as at be been but by can did do does for from had has have if in into is it its may no not of on or "
                 "our such than that the their then there these they this to was we were which will with".split())
_stem = lru_cache(maxsize=None)(stem)


def analyse(text):
    """Text to index words: lower case, no very common words, stems only."""
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class Index:
    def __init__(self, docs):
        """docs: {id: text}"""
        self.ids = list(docs)
        self.postings = defaultdict(dict)  # word -> {document number: [positions]}
        self.lengths = []
        for n, text in enumerate(docs.values()):
            words = analyse(text)
            self.lengths.append(len(words))
            for position, w in enumerate(words):
                self.postings[w].setdefault(n, []).append(position)
        self.n = len(self.ids)
        self.mean_length = sum(self.lengths) / max(self.n, 1)
        self._norms = None

    # ---- finding documents -------------------------------------------------
    def containing_all(self, query):
        found = [set(self.postings.get(w, ())) for w in analyse(query)]
        return {self.ids[n] for n in set.intersection(*found)} if found else set()

    def phrase(self, query):
        """Documents with these words next to each other, in this order."""
        words = analyse(query)
        if not words:
            return set()
        out = set()
        for n, starts in self.postings.get(words[0], {}).items():
            if any(all(s + i in self.postings.get(w, {}).get(n, ()) for i, w in enumerate(words[1:], 1)) for s in starts):
                out.add(self.ids[n])
        return out

    # ---- ranking documents -------------------------------------------------
    def count_overlap(self, query):
        """The simplest ranking: how many query words does the document contain?"""
        scores = Counter()
        for w in set(analyse(query)):
            scores.update(self.postings.get(w, {}).keys())
        return self._top(scores)

    def idf(self, w):
        """Rare words say more about a document than common ones."""
        return math.log(self.n / len(self.postings[w]))

    def tfidf(self, query):
        """Cosine similarity between the query and each document."""
        if self._norms is None:
            squares = [0.0] * self.n
            for w, docs in self.postings.items():
                for n, places in docs.items():
                    squares[n] += ((1 + math.log(len(places))) * self.idf(w)) ** 2
            self._norms = [math.sqrt(s) or 1 for s in squares]
        scores = Counter()
        for w, count in Counter(analyse(query)).items():
            if w in self.postings:
                for n, places in self.postings[w].items():
                    scores[n] += (1 + math.log(count)) * (1 + math.log(len(places))) * self.idf(w) ** 2 / self._norms[n]
        return self._top(scores)

    def bm25(self, query, k1=1.2, b=0.75):
        """TF-IDF with two fixes.

        k1: seeing a word ten times is not ten times better than seeing it once.
        b:  long documents contain more words by accident, so they are marked down.
        """
        return self._top(self._add_up(analyse(query), k1, b))

    def _add_up(self, words, k1, b):
        scores = Counter()
        for w in words:
            docs = self.postings.get(w, {})
            idf = math.log(1 + (self.n - len(docs) + 0.5) / (len(docs) + 0.5))
            for n, places in docs.items():
                tf = len(places)
                scores[n] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.lengths[n] / self.mean_length))
        return scores

    def explain(self, query, doc, k1=1.2, b=0.75):
        """Why was this document found? The points that each word of the query gives it, most important first.

        BM25 only adds up, so the points of all words together are exactly its score.
        """
        n = self.ids.index(doc)
        points = {w: count * self._add_up([w], k1, b)[n] for w, count in Counter(analyse(query)).items()}
        return sorted(points.items(), key=lambda r: (-r[1], r[0]))

    def _top(self, scores):
        return [(self.ids[n], s) for n, s in sorted(scores.items(), key=lambda r: (-r[1], r[0]))]
