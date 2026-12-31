import math

import pytest

from seeker.evaluate import gap, ndcg
from seeker.index import Index, analyse

DOCS = {"a": "The cat sat on the mat.", "b": "Cats and dogs. Dogs chase cats, and dogs bark.", "c": "Interest rates rose again.",
        "d": "A dog sat near the cat for a very long time while rain fell on the old roof and nobody came to open the door."}


@pytest.fixture
def index():
    return Index(DOCS)


def test_analyse():
    assert analyse("The Cats are running!") == ["cat", "run"]


def test_postings_hold_positions(index):
    assert index.postings["dog"][1] == [1, 2, 5]


def test_boolean_and_phrase(index):
    assert index.containing_all("cat dog") == {"b", "d"}
    assert index.phrase("dogs chase cats") == {"b"} and index.phrase("cats chase dogs") == set()
    assert index.containing_all("") == set() and index.phrase("unicorn") == set()


def test_bm25_by_hand(index):
    n, df, tf, length = 4, 2, 3, 7
    idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
    want = idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length / index.mean_length))
    assert index.lengths[1] == length
    assert dict(index.bm25("dogs"))["b"] == pytest.approx(want)


def test_explanation_adds_up_to_the_score(index):
    query = "cats and dogs and more dogs near a unicorn"
    parts, total = index.explain(query, "b"), dict(index.bm25(query))["b"]
    assert sum(points for _, points in parts) == pytest.approx(total)
    assert parts[0][0] == "dog" and dict(parts)["unicorn"] == 0  # the most important word comes first


def test_long_documents_are_marked_down(index):
    order = [d for d, _ in index.bm25("cat sat")]
    assert order[0] == "a" and order.index("a") < order.index("d")


def test_tfidf_matches_the_definition(index):
    # A document is most similar to itself, with a cosine of 1.
    from collections import Counter
    words = Counter(analyse(DOCS["b"]))
    norm = math.sqrt(sum(((1 + math.log(c)) * index.idf(w)) ** 2 for w, c in words.items()))
    top, score = index.tfidf(DOCS["b"])[0]
    assert top == "b" and score / norm == pytest.approx(1)


@pytest.mark.parametrize("method", ["count_overlap", "tfidf", "bm25"])
def test_unknown_words_find_nothing(index, method):
    assert getattr(index, method)("zebra") == []


def test_gap():
    assert gap([0.5, 0.7, 0.9], [0.4, 0.6, 0.8]) == [0.1, 0.1, 0.1]  # always 0.1 better, so there is no doubt
    middle, low, high = gap([1, 0] * 50, [0, 1] * 50)
    assert middle == 0 and low < 0 < high


def test_ndcg():
    assert ndcg(["x", "y"], {"x"}) == 1 and ndcg(["y", "x"], {"x"}) == pytest.approx(1 / math.log2(3)) and ndcg(["y"], {"x"}) == 0
