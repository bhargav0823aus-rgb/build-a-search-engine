# Build a Search Engine

<!-- series -->
*Project 3 of 20 in my NLP from scratch series. Previous: [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words) · next: [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling)*
<!-- /series -->

A search engine cannot read every document each time you type something. It reads them once and writes an index, like the one at the back of a book: for each word, a list of the places it appears. When you search, it only looks at the lists for your words.

This project builds that index from scratch. Then it ranks the results three ways, ending with BM25, a formula from the 1990s that many search systems still use as their default.

![How it works](images/how-it-works.png)

## A worked example

Three tiny documents:

1. The cat sat on the mat.
2. Cats and dogs. Dogs chase cats, and dogs bark.
3. Interest rates rose again.

After removing words like *the* and cutting endings, the index says where every word is:

| Word | Document 1 | Document 2 | Document 3 |
|---|---|---|---|
| cat | position 0 | positions 0, 4 | |
| dog | | positions 1, 2, 5 | |
| sat | position 1 | | |
| rate | | | position 1 |

Now search for **dogs**. Only document 2 is on the list. Its BM25 score has two parts:

- **How rare is the word?** One document in three has it: `log(1 + (3 - 1 + 0.5) / (1 + 0.5)) = 0.98`
- **How much does the document use it?** Three times, in a document that is longer than average (7 words, average 4.67): `3 × 2.2 / (3 + 1.2 × (0.25 + 0.75 × 7 / 4.67)) = 1.42`

Multiply them: **1.39**. Without the length penalty, the second part would be 1.57.

## How the code works

Everything is in [index.py](src/seeker/index.py).

### Building the index

```python
for n, text in enumerate(docs.values()):
    words = analyse(text)
    self.lengths.append(len(words))
    for position, w in enumerate(words):
        self.postings[w].setdefault(n, []).append(position)
```

Keeping positions, and not only counts, is what makes phrase search possible. *"dogs chase cats"* matches only if the three positions are in a row.

### Three ways to rank

1. **Count shared words.** Simple, but *cell* counts as much as *ribosomopathies*.
2. **TF-IDF.** Rare words count for more.
3. **BM25.** TF-IDF with two fixes for things that go wrong in practice:

```python
scores[n] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * self.lengths[n] / self.mean_length))
```

- `k1` means that seeing a word ten times is not ten times better than seeing it once.
- `b` marks down long documents, because they contain more words by accident.

## Results

Tested on [SciFact](https://huggingface.co/datasets/BeIR/scifact): 300 scientific claims, where experts have marked which of 5,183 papers support or reject each one.

![Results](results/scores.png)

| Method | nDCG@10 | First result is right | Share of right papers in the top 10 |
|---|---|---|---|
| Count shared words | 0.537 | 42.0% | 67.1% |
| TF-IDF | 0.647 | 48.7% | 82.7% |
| **BM25, usual settings** | **0.685** | 54.7% | 82.3% |
| BM25, tuned on the training queries | 0.681 | 55.0% | 81.4% |

*nDCG@10 is 1 when every right answer is at the top, and drops as they slip down the list.*

- **It matches the published score.** The BEIR benchmark reports 0.665 for BM25 on this data. Small differences come from how words are cleaned up.
- **BM25 really is better than TF-IDF here.** The gap is 0.04, with a 95% interval of 0.018 to 0.060.
- **Tuning did not help.** The best settings on the training queries were slightly worse on the test queries. The heat map shows why: every setting scores between 0.686 and 0.697, so there was very little to gain.

It indexes all 5,183 papers in under 2 seconds, and answers a query in about 5 milliseconds.

## Where it goes wrong

For 28 of the 300 claims, the right paper is not even in the top 50. In 21 of those, the claim and the paper share two words or fewer. They use **different words for the same thing**:

| Claim | The right paper | Shared words |
|---|---|---|
| Obesity decreases life quality. | *Body-mass index and cause-specific mortality in 900 000 adults...* | none |
| 0-dimensional biomaterials show inductive properties. | *New opportunities: the use of nanotechnologies to manipulate and track stem cells...* | none |
| Silencing of **Bcl2** is important for the maintenance and progression of tumors. | *Antiapoptotic **BCL-2** is required for maintenance of a model leukemia...* | "maintenance" and "tumor" |

The last one is painful. It is the same gene, but the hyphen turns *BCL-2* into two words.

This is the limit of matching words. Embeddings, which compare meaning, can help. I build those in [how-words-become-vectors](https://github.com/bhargav0823aus-rgb/how-words-become-vectors).

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 25 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

## Run it

```bash
pip install -e .[dev]
python -m pytest                # needs no data
python download.py              # 5 MB
python -m seeker.evaluate
python -m seeker.plots
```

```python
from seeker.index import Index

index = Index({"a": "The cat sat on the mat.", "b": "Dogs chase cats."})
index.bm25("cats")              # ranked list of (document, score)
index.phrase("dogs chase cats") # {'b'}
```

## Limits

- The whole index sits in memory, in ordinary Python dictionaries. Real engines compress it and keep it on disk.
- There is no spelling correction, so a typo finds nothing.

## Credits

- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009)
- Wadden et al., *Fact or Fiction: Verifying Scientific Claims* (2020), and Thakur et al., *BEIR* (2021)
- M. F. Porter's stemming algorithm, which I build step by step in [cleaning-messy-text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text)

<!-- series -->
## The whole series

<details>
<summary>All 20 projects</summary>

**Text basics**

1. [Cleaning Messy Text](https://github.com/bhargav0823aus-rgb/cleaning-messy-text): tokeniser, sentence splitter, stemmer
2. [Three Ways to Split Words](https://github.com/bhargav0823aus-rgb/three-ways-to-split-words): BPE, WordPiece, Unigram
3. **Build a Search Engine**: inverted index, TF-IDF, BM25 (you are here)
4. [Fix My Spelling](https://github.com/bhargav0823aus-rgb/fix-my-spelling): edit distance, noisy channel
5. [Predict the Next Word](https://github.com/bhargav0823aus-rgb/predict-the-next-word): n-grams, Kneser-Ney

**Classic machine learning**

6. [Is This Spam?](https://github.com/bhargav0823aus-rgb/is-this-spam): Naive Bayes
7. [Good Review, Bad Review](https://github.com/bhargav0823aus-rgb/good-review-bad-review): logistic regression
8. [Name That Word Type](https://github.com/bhargav0823aus-rgb/name-that-word-type): hidden Markov model, Viterbi
9. [Find the Names](https://github.com/bhargav0823aus-rgb/find-the-names): conditional random field
10. [How Sentences Fit Together](https://github.com/bhargav0823aus-rgb/how-sentences-fit-together): dependency parser
11. [What Is This About?](https://github.com/bhargav0823aus-rgb/what-is-this-about): LDA topic model
12. [The Short Version](https://github.com/bhargav0823aus-rgb/the-short-version): TextRank, ROUGE

**Neural networks**

13. [Tiny Autograd](https://github.com/bhargav0823aus-rgb/tiny-autograd): automatic differentiation
14. [Networks With Memory](https://github.com/bhargav0823aus-rgb/networks-with-memory): RNN, GRU, LSTM
15. [Reading With Filters](https://github.com/bhargav0823aus-rgb/reading-with-filters): convolutional network
16. [Translate With Attention](https://github.com/bhargav0823aus-rgb/translate-with-attention): seq2seq with attention, BLEU

**Modern language models**

17. [BERT in Miniature](https://github.com/bhargav0823aus-rgb/bert-in-miniature): masked language model
18. [Fine-Tune With Less](https://github.com/bhargav0823aus-rgb/fine-tune-with-less): LoRA
19. [Choosing the Next Word](https://github.com/bhargav0823aus-rgb/choosing-the-next-word): beam search, top-p, speculative decoding
20. [Teach by Preference](https://github.com/bhargav0823aus-rgb/teach-by-preference): DPO

</details>
<!-- /series -->
