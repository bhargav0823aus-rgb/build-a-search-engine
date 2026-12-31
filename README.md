# Search Engine Using BM25

A search engine cannot read every document each time you type something. It reads them once and writes an index, like the one at the back of a book: for each word, a list of the places it appears. When you search, it only looks at the lists for your words.

This project builds that index from scratch. Then it ranks the results three ways, ending with BM25, a formula from the 1990s that many search systems still use as their default.

![How it works](images/how-it-works.png)

## Where this is used

BM25 may be thirty years old, but you use it often. It is the standard ranking in Lucene, the software inside Elasticsearch, OpenSearch and Solr. These run the search boxes of countless shops, newspapers and company websites.

It has also become important again for a new reason. **Chatbots that answer from documents** have to find the right passage first. Searching by meaning is popular for that, but it can miss exact names, numbers and codes. So many systems run both and combine the results, and the word-matching half is usually BM25.

**A little history.** In 1972 Karen Spärck Jones had the idea that rare words should count for more. That is still in every method on this page. BM25 was developed at City University in London in the early 1990s. The letters stand for "best matching", and 25 is simply the number of the attempt that worked best.

### The words used on this page

| Term | Meaning |
|---|---|
| Document | anything you can find: a web page, an email, a research paper |
| Query | what somebody types into the search box |
| Inverted index | for every word, the list of documents that contain it. "Inverted", because normally a document lists its words |
| Posting | one entry in such a list: this word, this document, these positions |
| Ranking | the order of the results |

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

### The same search, step by step

Now a query with two words: **Cats and dogs**.

1. **Clean the query** in the same way as the documents. *And* is dropped, and the endings are cut: `cat`, `dog`.
2. **Fetch two lists.** `cat` is in documents 1 and 2, and `dog` only in document 2. Document 3 is never looked at.
3. **Score every document on the lists**, one word at a time:

| | cat (rareness 0.47) | dog (rareness 0.98) | Total |
|---|---|---|---|
| Document 1 | 0.55 | not in it | 0.55 |
| Document 2 | 0.57 | 1.39 | **1.96** |

4. **Sort.** Document 2 wins, then document 1.

*Cat* is worth less than *dog*, because two of the three documents have it. A word that is everywhere says nothing about any of them.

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

![What k1 and b do](images/k1-and-b.png)

**Left:** in TF-IDF, a word that appears more often always adds something. In BM25, the value flattens out. With the usual `k1` of 1.2, it can never pass 2.2, however often the word appears. This stops a page from winning by repeating one word a hundred times.

**Right:** the same word in a document that is twice as long as the average counts for only 0.71. In a document half the average length, it counts for 1.26.

**The small numbers in the formula have a purpose too.** In `log(1 + (n - df + 0.5) / (df + 0.5))`, `n` is the number of documents and `df` is how many of them have the word. Without the 1, a word that is in more than half of all documents would get a *negative* value, and finding it would push a document down.

**Phrase search** uses the positions. For *"dogs chase cats"* it goes through every place where *dog* stands (1, 2 and 5 in document 2) and checks whether the next words follow directly. From position 2 it finds *chase* at 3 and *cat* at 4, so the phrase is there.

### Why was this document found?

A score alone does not tell you much. But BM25 only adds up, so it can be taken apart again, word by word:

```python
index.explain("Patients in stable partnerships have a faster progression from HIV to AIDS.", paper)
# [('partnership', 11.3), ('aid', 6.9), ('hiv', 6.5), ('stabl', 6.3), ('progress', 3.9), ('patient', 2.4), ('faster', 0)]
```

This is a real claim from the test data. Here are the paper that came first, which is the right one, and the paper that came second:

![Why the right paper won](results/why.png)

Both papers are about HIV and AIDS, and both get points for that. *Partnership* decides it. Only 9 of the 5,183 papers contain this word, so it is worth more than any other. *Patient* is in 1,134 of them and counts for little. *Faster* is missing in the right paper, but nothing is taken away for that. It only misses the points it could have had.

The picture also shows a weakness. *AIDS* has turned into *aid*, because the ending is cut off. A paper about hearing aids would get points for it too.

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

It indexes all 5,183 papers in under 2 seconds, and answers a query in about 6 milliseconds.

### How the score works

A searcher looks at the first results and hardly ever at the tenth. **nDCG@10** follows that idea. A right answer counts less, the further down it is:

| Place in the list | 1 | 2 | 3 | 5 | 10 | below 10 |
|---|---|---|---|---|---|---|
| Value | 1 | 0.63 | 0.50 | 0.39 | 0.29 | 0 |

If a query has two right papers and they come in places 1 and 4, that gives 1 + 0.43 = 1.43. The best possible result would be places 1 and 2, which gives 1.63. So the score is 1.43 / 1.63 = **0.88**. The numbers in the table above are averages over all 300 claims.

**The interval** answers a simple question: would the lead survive with other claims? I drew 300 claims from the 300, with repeats, 10,000 times, and calculated the gap each time. In 95% of these draws it lay between 0.018 and 0.060. If the lead were only luck, that range would include zero.

## Where it goes wrong

For 28 of the 300 claims, the right paper is not even in the top 50. In 21 of those, the claim and the paper share two words or fewer. They use **different words for the same thing**:

| Claim | The right paper | Shared words |
|---|---|---|
| Obesity decreases life quality. | *Body-mass index and cause-specific mortality in 900 000 adults...* | none |
| 0-dimensional biomaterials show inductive properties. | *New opportunities: the use of nanotechnologies to manipulate and track stem cells...* | none |
| Silencing of **Bcl2** is important for the maintenance and progression of tumors. | *Antiapoptotic **BCL-2** is required for maintenance of a model leukemia...* | "maintenance" and "tumor" |

The last one is painful. It is the same gene, but the hyphen turns *BCL-2* into two words.

This is the limit of matching words. Embeddings, which compare meaning, can help. I build those in [word-embeddings-from-scratch](https://github.com/bhargav0823aus-rgb/word-embeddings-from-scratch).

## Code map

![Every file and function](docs/code-map.png)

**[Read the full guide](docs/CODE_MAP.md)** to see why each of these 28 functions, classes and methods is there, and what uses it. Every name in the guide links to its code.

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
index.explain("cats", "a")      # the points of each word in document a
```

## Questions you might ask

**Why drop words like *the*?** They are in almost every document, so they say nothing, and their lists would be the longest of all. There is a price, though. A search for *to be or not to be* finds nothing here, because all of its words are on the list of words to drop.

**Why cut the endings?** So that *cats* also finds *cat*. The price is that a few unrelated words are mixed up, for example *organ* and *organization*.

**Why is there no artificial intelligence in it?** Because this has to be the starting point. BM25 needs no training, runs on any laptop, and you can see exactly why a document was found. A more complicated system is only worth its cost if it beats this one.

**What would I add next?** First, treat *BCL-2* and *Bcl2* as the same word, because that mistake is easy to avoid. Then combine this with a search by meaning, for claims that share no words with their paper.

## Limits

- The whole index sits in memory, in ordinary Python dictionaries. Real engines compress it and keep it on disk.
- There is no spelling correction, so a typo finds nothing.

## Credits

- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009)
- Wadden et al., *Fact or Fiction: Verifying Scientific Claims* (2020), and Thakur et al., *BEIR* (2021)
- M. F. Porter's stemming algorithm, which I build step by step in [text-preprocessing-using-regex-and-stemming](https://github.com/bhargav0823aus-rgb/text-preprocessing-using-regex-and-stemming)
