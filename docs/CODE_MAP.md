# Code map: Search Engine Using BM25

Every file, class, method and function in this project: what it does, and why it is there.

![Code map](code-map.png)


## Files

| File | What it is for | Uses |
|---|---|---|
| [index.py](../src/seeker/index.py) | The search engine: the index and three ways to rank. | [stemmer.py](#stemmerpy) |
| [stemmer.py](../src/seeker/stemmer.py) | The Porter stemmer: cuts word endings in five steps of rules. | nothing else here |
| [evaluate.py](../src/seeker/evaluate.py) | Scores the rankings on real scientific claims. | [index.py](#indexpy) |
| [plots.py](../src/seeker/plots.py) | Draws the pictures. | nothing else here |
| [download.py](../download.py) | Fetches the public data this project uses. | nothing else here |

## index.py

The search engine: the index and three ways to rank.

Documents get a running number, and the lists only store these numbers. `postings` is a dictionary of dictionaries: `postings["dog"]` gives `{1: [1, 2, 5]}`, which means "document number 1, at positions 1, 2 and 5".

The three ranking methods all follow the same plan. They go through the words of the query, fetch the list for each word, and add something to the score of every document on it. They differ only in what they add.

`_stem` remembers every word that it has cut before. Most words in a collection are repeats, so this saves most of the work.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`analyse()`](../src/seeker/index.py#L18) | Turns text into lower-case stems without very common words<br>*Takes* `text` | Documents and queries must be cleaned in the same way to match | `Index.__init__`, `Index.bm25`, `Index.containing_all`, `Index.count_overlap` and 3 more |
| [`class Index`](../src/seeker/index.py#L23) | Holds, for each word, the documents and positions where it appears | Searching looks at these lists and never reads the documents again | `main` in evaluate.py |
| [`.__init__()`](../src/seeker/index.py#L24) | Reads every document once and fills in the lists<br>*Takes* `docs` | All the slow work is done here, only once | runs when you create one |
| [`.containing_all()`](../src/seeker/index.py#L39) | Finds documents that contain every query word<br>*Takes* `query` | The simplest kind of search | the tests, or you |
| [`.phrase()`](../src/seeker/index.py#L43) | Finds documents with the words next to each other, in order<br>*Takes* `query` | This is why the index stores positions, not only counts | the tests, or you |
| [`.count_overlap()`](../src/seeker/index.py#L55) | Ranks by how many query words a document contains<br>*Takes* `query` | The baseline that the others have to beat | `main` in evaluate.py |
| [`.idf()`](../src/seeker/index.py#L62) | Works out how rare a word is<br>*Takes* `w` | Rare words say more about a document than common ones | `.tfidf()` |
| [`.tfidf()`](../src/seeker/index.py#L66) | Ranks by TF-IDF, comparing the query and each document as directions<br>*Takes* `query` | The classic method, before BM25 | `main` in evaluate.py |
| [`.bm25()`](../src/seeker/index.py#L81) | Scores each document by how rare the words are and how often it uses them<br>*Takes* `query`, `k1=1.2`, `b=0.75` | Better than TF-IDF, because repeats count less and less, and long documents are marked down | `main` in evaluate.py |
| [`._add_up()`](../src/seeker/index.py#L89) | Adds up the points of the query words for every document<br>*Takes* `words`, `k1`, `b` | Shared by the ranking and the explanation, so the two can never disagree | `.bm25()`, `.explain()` |
| [`.explain()`](../src/seeker/index.py#L99) | Lists how many points each query word gives to one document<br>*Takes* `query`, `doc`, `k1=1.2`, `b=0.75` | A single score does not say why a document was found. This does | `main` in evaluate.py |
| [`._top()`](../src/seeker/index.py#L108) | Sorts documents by score<br>*Takes* `scores` | Shared by all three rankings | `.count_overlap()`, `.tfidf()`, `.bm25()` |

## stemmer.py

The Porter stemmer: cuts word endings in five steps of rules.

The first five functions each answer one small question about a word, such as "does it contain a vowel?". The rules are built from these questions. `stem_steps` then runs the rules in Porter's order and keeps the word after every step, which makes mistakes easy to find.

The lists `STEP2`, `STEP3` and `STEP4` are the rules themselves. They follow the version that Porter published later as code. It differs from his paper in a few small places, such as `bli` in place of `abli`, and an extra rule for `logi`.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`is_consonant()`](../src/seeker/stemmer.py#L8) | Says whether one letter acts as a consonant<br>*Takes* `w`, `i` | The rules depend on it, and y can be either (yes, sky) | `ends_cvc`, `ends_double`, `has_vowel`, `measure` |
| [`measure()`](../src/seeker/stemmer.py#L14) | Counts how often vowels are followed by consonants<br>*Takes* `stem` | Tells the rules whether enough word is left to cut safely | `_replace`, `stem_steps` |
| [`has_vowel()`](../src/seeker/stemmer.py#L19) | Checks that a stem contains a vowel<br>*Takes* `stem` | Stops sing from being cut to s | `stem_steps` |
| [`ends_double()`](../src/seeker/stemmer.py#L23) | Checks for a doubled consonant at the end<br>*Takes* `w` | Turns hopping into hop, not hopp | `stem_steps` |
| [`ends_cvc()`](../src/seeker/stemmer.py#L27) | Checks for consonant, vowel, consonant at the end<br>*Takes* `w` | Decides when to put an e back, as in filing to file | `stem_steps` |
| [`_replace()`](../src/seeker/stemmer.py#L41) | Swaps the longest matching ending for a shorter one<br>*Takes* `w`, `rules` | Steps 2 and 3 are both long lists of such swaps | `stem_steps` |
| [`stem_steps()`](../src/seeker/stemmer.py#L49) | Runs all the steps and keeps the word after each one<br>*Takes* `word` | Lets you watch a word shrink | `stem` |
| [`stem()`](../src/seeker/stemmer.py#L112) | Returns only the final stem<br>*Takes* `word` | The function that everything else calls | `_stem` in index.py, `has_vowel`, `measure` |

## evaluate.py

Scores the rankings on real scientific claims.

SciFact comes with two sets of claims. The settings `k1` and `b` are chosen on the training claims, and the final scores are measured on the test claims. If both were done on the same claims, the result would look better than it is.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`load()`](../src/seeker/evaluate.py#L19) | Reads the papers, the claims and the right answers | Everything comes from the SciFact data set | `main` |
| [`ndcg()`](../src/seeker/evaluate.py#L34) | Scores one ranking from 0 to 1, with more credit for right answers near the top<br>*Takes* `ranked`, `right`, `k=10` | The usual measure for search quality | `main`, `score` |
| [`score()`](../src/seeker/evaluate.py#L40) | Averages three measures over all queries<br>*Takes* `search`, `texts`, `answers` | Used for every ranking method | `main` |
| [`gap()`](../src/seeker/evaluate.py#L48) | Compares two methods on the same searches, with a 95% interval<br>*Takes* `a`, `b`, `rounds=10000` | A small lead could be luck. This shows how much it would change with other searches | `main` |
| [`main()`](../src/seeker/evaluate.py#L55) | Tunes BM25 on the training queries, then scores every method on the test queries | Produces the numbers in the README | you, from the command line |

## plots.py

Draws the pictures.

The heat map is the part to look at. If one corner were much darker than the rest, tuning would matter. It is almost one colour, so it does not.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`why()`](../src/seeker/plots.py#L16) | Draws the points of the best two papers, word by word<br>*Takes* `example`, `path` | Shows how one rare word decides the order | `main` |
| [`main()`](../src/seeker/plots.py#L31) | Draws the comparison and a heat map of the tuning | Produces the pictures in the README | you, from the command line |

## download.py

Fetches the public data this project uses.

Each entry in `FILES` holds an address and a size limit in megabytes. A file that is already there is skipped. If a download turns out larger than its limit, the program stops, because then something other than the expected file is arriving.

| Name | What it does | Why it is there | Used by |
|---|---|---|---|
| [`main()`](../download.py#L15) | Downloads each file once, and stops if a file is larger than expected | The data belongs to others, so it is fetched from them and not stored here | you, from the command line |

## Tests

Each test checks one promise that the code makes.

**[test_seeker.py](../tests/test_seeker.py)**

- Analyse
- Postings hold positions
- Boolean and phrase
- Bm25 by hand
- Explanation adds up to the score
- Long documents are marked down
- Tfidf matches the definition
- Unknown words find nothing
- Gap
- Ndcg
