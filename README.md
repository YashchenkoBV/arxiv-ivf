# arxiv-ivf

Disk-based vector search engine on SQLite (IVF index, hybrid filters, streaming updates), a from-scratch implementation of Apple's MicroNN paper ([Pound et al., arXiv:2504.05573](https://arxiv.org/abs/2504.05573)), demoed on semantic search over 199,000 arXiv abstracts.

The engine is about 250 lines of Python in `vectordb.py` and `clustering.py`. It uses the standard `sqlite3` module and numpy, and nothing else.

## How it works

Storage. Every vector is a 1,024-byte blob (256 float32 numbers) in one SQLite table. The table is `WITHOUT ROWID` with primary key `(partition_id, asset_id)`, so it is a B-tree sorted by partition and the vectors of one partition are stored next to each other. Centroids and attributes (`category`, `year`) are separate tables. The page size is 16 KB so that a vector fits inside a B-tree page, and the journal mode is WAL.

Index build (paper Algorithm 1, `clustering.py`). Mini-batch k-means with `k = N // 100` clusters. Each iteration samples 4,096 vectors from SQLite, so the build never holds all vectors in memory. The paper says that assignment "uses a penalty term for large clusters" and gives no formula; this implementation assigns a vector to the centroid with the smallest

    squared distance + lam * count[c] / mean(count)

where `count[c]` is the number of training vectors the centroid has received. The final assignment of every vector uses the plain nearest centroid.

Search (paper Algorithm 2, `VectorDB.ann`). The centroids are kept in memory (2 MB). A query is compared with all of them, the `n` nearest partitions and the delta-store are read from disk with one `WHERE partition_id IN (...)` query, and all distances are computed in one matrix product.

Hybrid search (paper section 3.5, `VectorDB.search`). A filter is a SQL condition over the attributes, for example `category = ? AND year >= ?`. There are two plans. Post-filter runs the ANN search and applies the filter inside the partition scan. Pre-filter fetches the vector of every matching asset and searches them exactly. The optimizer counts the matching assets and picks pre-filter when there are fewer than `n * 100`, the number of vectors the index would scan (paper eq. 2 and 3).

Updates (paper section 3.6). `upsert` writes new vectors to the delta-store, which is the reserved partition id -1 in the same table, and every query scans it. `flush_delta` moves each of them to the partition with the nearest centroid and shifts that centroid as a running mean. `needs_rebuild` is true once the average partition is 1.5 times its target size.

## Results

MacBook Pro M2 Max, 199,000 vectors, 1,000 held-out abstracts as queries, recall@10 against brute force. All numbers are warm-cache.

### Recall and latency

Exact search (`VectorDB.knn`, a full scan) takes 103 ms per query. ANN search with `lam = 0.3`:

| n | recall@10 | ms per query | vectors scanned |
|---:|---:|---:|---:|
| 1 | 0.344 | 0.30 | 107 |
| 2 | 0.499 | 0.36 | 212 |
| 5 | 0.700 | 0.51 | 516 |
| 10 | 0.810 | 0.78 | 1,003 |
| 20 | 0.890 | 1.27 | 1,939 |
| 50 | 0.951 | 2.82 | 4,515 |
| 100 | 0.975 | 5.55 | 8,698 |
| 200 | 0.989 | 12.04 | 17,570 |

![recall](plots/recall.png)

### The balance penalty

| lam | partition size std | largest partition | recall@10 at n = 20 | ms at n = 20 | vectors scanned at n = 20 |
|---:|---:|---:|---:|---:|---:|
| 0 (plain k-means) | 144 | 806 | 0.941 | 3.21 | 4,990 |
| 0.1 | 68 | 244 | 0.914 | 1.68 | 2,662 |
| 0.3 | 26 | 183 | 0.890 | 1.27 | 1,939 |
| 1 | 20 | 189 | 0.888 | 1.28 | 1,924 |

Plain k-means has the highest recall at a fixed `n` because each probe reads more: queries tend to fall into the oversized partitions. At equal latency the penalty is ahead, for example 0.914 against 0.893 at 1.7 ms (`lam = 0.1, n = 20` against `lam = 0, n = 10`). The index uses `lam = 0.3`, where a probe reads 97 vectors on average, close to the target of 100 that the optimizer assumes.

![partition sizes](plots/partition_sizes.png)

### Hybrid search

`n = 50`, so the optimizer's threshold is 5,000 matches. Each cell is recall@10 / ms per query over 100 queries.

| filter | matches | optimizer | pre-filter | post-filter |
|---|---:|---|---:|---:|
| `year >= 2024` | 89,840 | post-filter | 1.000 / 337.53 | 0.926 / 4.98 |
| `category = cs.CV` | 37,866 | post-filter | 1.000 / 139.80 | 0.736 / 4.80 |
| `year <= 2010` | 5,336 | post-filter | 1.000 / 24.04 | 0.619 / 4.38 |
| `category = cs.DB` | 1,943 | pre-filter | 1.000 / 6.65 | 0.450 / 4.63 |
| `year <= 2005` | 1,104 | pre-filter | 1.000 / 5.23 | 0.487 / 4.02 |
| `(category = cs.CV OR category = cs.LG) AND year <= 2012` | 660 | pre-filter | 1.000 / 12.80 | 0.346 / 4.03 |

Pre-filter is exact and its cost grows with the number of matches. Post-filter costs the same for every filter and loses recall as the filter gets rarer. The optimizer avoids both extremes. Just above the threshold (`year <= 2010`) it still picks post-filter and recall is 0.62; the paper reports the same dip (its Figure 7b) and leaves the threshold to the client.

### Streaming updates

On a copy of the database: the index is built on 120,000 vectors and the other 79,000 are inserted in batches of 10,000. `n = 50`, 200 queries, each cell is recall@10 / ms per query.

| vectors | average partition | batch in delta-store | after flush | after rebuild |
|---:|---:|---:|---:|---:|
| 130,000 | 108 | 0.959 / 10.15 | 0.954 / 3.38 | |
| 140,000 | 117 | 0.956 / 10.67 | 0.954 / 3.56 | |
| 150,000 | 125 | 0.958 / 10.60 | 0.956 / 4.15 | |
| 160,000 | 133 | 0.960 / 10.74 | 0.957 / 4.41 | |
| 170,000 | 142 | 0.959 / 10.97 | 0.959 / 4.75 | |
| 180,000 | 150 | 0.963 / 10.62 | 0.961 / 4.66 | |
| 190,000 | 158 | 0.966 / 10.41 | 0.963 / 4.36 | 0.955 / 2.90 |
| 199,000 | 105 | 0.958 / 8.34 | 0.954 / 3.26 | |

A delta-store of 10,000 vectors roughly triples query time, because every query scans all of it. Flushing costs less than half a point of recall. Partitions grow with every flush and latency grows with them; the rebuild at 190,000 vectors brings it back.

### Memory

Peak memory allocated by one query, measured with `tracemalloc`. The database file is 510 MB.

| search | MB |
|---|---:|
| exact, all vectors loaded into memory | 452.4 |
| exact, `VectorDB.knn` (scan in batches) | 22.2 |
| ANN, n = 50 | 9.4 |

The centroids add 2.0 MB and SQLite's page cache is capped at 2 MB.

### What the partitions contain

The clustering only sees text. On average 61% of a partition belongs to one arXiv category; a random split would give 19%. Top terms of a few partitions, obtained by mapping the centroid back to the vocabulary:

| partition | size | main category | top terms |
|---:|---:|---|---|
| 32 | 106 | cs.SE 82% | llm, llms, code, language, software, large, program |
| 149 | 113 | cs.CV 100% | face, images, facial, image, generative, adversarial, recognition |
| 534 | 104 | cs.LG 62% | quantum, classical, machine, learning, computing, neural, hybrid |
| 1012 | 63 | cs.CR 60% | query, privacy, queries, security, data, private, secure |
| 1816 | 91 | cs.SI 62% | nodes, network, networks, node, edge, random, graph |

## Differences from the paper

- Python and numpy instead of native code; the numbers are not comparable with the paper's.
- Embeddings are TF-IDF followed by SVD to 256 dimensions (latent semantic analysis), so search matches vocabulary more than meaning.
- The balance penalty formula is my own; the paper gives none.
- Search is single-threaded and uses `np.argpartition` where the paper uses worker threads with one heap each.
- The optimizer counts matching rows exactly (capped at `n * 100`) where the paper estimates them from histograms. Because the whole filter is counted at once, the paper's rule for combining predicates (minimum for AND, sum for OR) is not needed.
- A filter is a SQL condition passed through to SQLite, so the caller is trusted.
- The rebuild check is called by the client; there is no background index monitor.
- No batch query processing, no full-text (FTS5) filters, no concurrent access in the benchmarks.
- Attributes are two fixed columns, `category` and `year`.

## Run it

Download the [arXiv metadata snapshot](https://www.kaggle.com/datasets/Cornell-University/arxiv) from Kaggle and unzip it to `data/arxiv-metadata-oai-snapshot.json`.

    uv sync
    uv run load_arxiv.py
    uv run bench.py exact
    uv run bench.py recall
    uv run bench.py build
    uv run bench.py hybrid
    uv run bench.py updates
    uv run bench.py memory
    uv run analyze.py

    uv run cli.py search "retrieval augmented generation" --since 2024 --exact
    uv run cli.py add "A title" "An abstract" --cat cs.DB --year 2026
    uv run cli.py flush

The slice is a uniform random sample of 200,000 papers whose primary category is `cs.*` or `stat.ML`, from 881,557 such papers in the snapshot. 1,000 of them are held out as queries.

## Files

| file | contents |
|---|---|
| `vectordb.py` | the engine: schema, upsert, delete, build, flush, exact and ANN search, hybrid plans and the optimizer |
| `clustering.py` | Algorithm 1, balanced mini-batch k-means in numpy |
| `embed.py` | TF-IDF and SVD embedding |
| `load_arxiv.py` | builds the database from the snapshot |
| `bench.py` | benchmarks: exact, build, recall, hybrid, updates, memory |
| `analyze.py` | partition sizes, category purity, top terms |
| `cli.py` | search, add and flush from the command line |
