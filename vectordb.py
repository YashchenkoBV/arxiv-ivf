"""Disk-based vector database on SQLite with an IVF index (after MicroNN, arXiv:2504.05573)."""
import sqlite3

import numpy as np

import clustering

DIM = 256          # vector dimension (what embed.py produces)
DELTA = -1         # partition id reserved for the delta-store: vectors not yet in the index
TARGET_SIZE = 100  # target number of vectors per partition (the paper's default)

SCHEMA = """
CREATE TABLE IF NOT EXISTS vectors (
  partition_id INTEGER NOT NULL,
  asset_id     INTEGER NOT NULL,
  vector       BLOB NOT NULL,             -- raw float32 bytes
  PRIMARY KEY (partition_id, asset_id)    -- rows of one partition are stored together
) WITHOUT ROWID;
CREATE UNIQUE INDEX IF NOT EXISTS vectors_asset ON vectors(asset_id);

CREATE TABLE IF NOT EXISTS centroids (
  partition_id INTEGER PRIMARY KEY,
  centroid     BLOB NOT NULL,
  size         INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS attributes (
  asset_id INTEGER PRIMARY KEY,
  category TEXT NOT NULL,
  year     INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS attr_category ON attributes(category);
CREATE INDEX IF NOT EXISTS attr_year     ON attributes(year);
"""


def to_matrix(blobs):
    """Vector blobs -> float32 matrix, one vector per row. No parsing: the blob is the array."""
    return np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(-1, DIM)


def ComputeDistance(V, q):
    """Squared L2 distance from q to every row of V. Both are unit vectors, so it is 2 - 2 * dot."""
    return 2 - 2 * (V @ q)


def FindNearestCentroids(P, q, n):
    """Ids of the n partitions whose centroids are nearest to q.
    Centroids are means, not unit vectors, so this needs the full distance formula."""
    d = clustering.distances(q[None, :], P)[0]
    return np.argsort(d)[:n].tolist()


def top_k(ids, d, K):
    """The K smallest distances as [(asset_id, distance), ...], nearest first."""
    K = min(K, len(d))
    if K == 0:
        return []
    best = np.argpartition(d, K - 1)[:K]
    best = best[np.argsort(d[best])]
    return [(ids[i], float(d[i])) for i in best]


class VectorDB:
    def __init__(self, path):
        self.con = sqlite3.connect(path)
        self.con.execute("PRAGMA page_size = 16384")  # a 1 KB vector fits inside a B-tree page
        self.con.execute("PRAGMA journal_mode = WAL")
        self.con.executescript(SCHEMA)
        rows = self.con.execute("SELECT centroid FROM centroids ORDER BY partition_id").fetchall()
        self.centroids = to_matrix([r[0] for r in rows])  # kept in memory; row i = partition i

    # ---- the vector set X of Algorithm 1: len(X), X.sample(s), X.batches() ----

    def __len__(self):
        return self.con.execute("SELECT COUNT(*) FROM vectors").fetchone()[0]

    def sample(self, s):
        """s vectors picked at random, as a matrix."""
        rows = self.con.execute(
            "SELECT vector FROM vectors WHERE asset_id IN"
            " (SELECT asset_id FROM vectors ORDER BY random() LIMIT ?)", (s,)).fetchall()
        return to_matrix([r[0] for r in rows])

    def batches(self, size=4096):
        """Scan all vectors; yields (asset_ids, matrix) for `size` vectors at a time."""
        cur = self.con.execute("SELECT asset_id, vector FROM vectors")
        while rows := cur.fetchmany(size):
            yield [r[0] for r in rows], to_matrix([r[1] for r in rows])

    def Scan(self, C, where=None, params=()):
        """Read the partitions listed in C from disk: (asset_ids, matrix).
        With a filter, each vector is joined to its attributes during the scan and only
        the vectors that satisfy `where` are returned (paper Figure 2)."""
        marks = ",".join("?" * len(C))
        sql = f"SELECT asset_id, vector FROM vectors WHERE partition_id IN ({marks})"
        if where:  # CROSS JOIN keeps this order: scan the partitions, look up each attribute row
            sql = (f"SELECT asset_id, vector FROM vectors CROSS JOIN attributes USING (asset_id)"
                   f" WHERE partition_id IN ({marks}) AND ({where})")
        rows = self.con.execute(sql, (*C, *params)).fetchall()
        return [r[0] for r in rows], to_matrix([r[1] for r in rows])

    # ---- search ----

    def knn(self, q, K):
        """Exact K nearest neighbours: scan every vector."""
        ids, d = [], []
        for batch_ids, V in self.batches():
            ids += batch_ids
            d.append(ComputeDistance(V, q))
        return top_k(ids, np.concatenate(d), K)

    def ann(self, q, K, n, where=None, params=()):
        """Paper Algorithm 2. Input: query vector q, limit K, number of partitions to scan n.
        Output: the K nearest vectors found and their distances to q.
        With `where` this is the post-filtering plan: the filter is applied inside the scan."""
        P = self.centroids  # 1: cluster centroids form the index
        C = FindNearestCentroids(P, q, n) + [DELTA]  # 3: n nearest partitions and the delta-store
        ids, V = self.Scan(C, where, params)  # 4-5: scan the n + 1 partitions
        d = ComputeDistance(V, q)  # 6: every distance in one matrix product
        return top_k(ids, d, K)  # 2, 7-11: keep the K nearest, sorted

    def prefilter(self, q, K, where, params=()):
        """Pre-filtering plan (paper 3.5): take every asset that satisfies the filter, fetch
        its vector, search them exactly. 100% recall; cost grows with the number of matches."""
        rows = self.con.execute(
            f"SELECT asset_id, vector FROM attributes CROSS JOIN vectors USING (asset_id)"
            f" WHERE {where}", params).fetchall()
        ids, V = [r[0] for r in rows], to_matrix([r[1] for r in rows])
        return top_k(ids, ComputeDistance(V, q), K)

    def choose_plan(self, n, where, params=()):
        """Query optimizer (paper 3.5.1): pre-filter if F_filters < F_IVF, else post-filter.
        F_IVF = n * p / |R| is the share of vectors the index would scan (eq. 2) and
        F_filters = matches / |R| is the share that passes the filter (eq. 3).
        |R| is on both sides, so the counts are compared directly."""
        scanned = n * TARGET_SIZE  # n * p
        matches = self.con.execute(  # exact count, but it stops counting at `scanned`
            f"SELECT COUNT(*) FROM (SELECT 1 FROM attributes WHERE {where} LIMIT ?)",
            (*params, scanned)).fetchone()[0]
        return "pre-filter" if matches < scanned else "post-filter"

    def search(self, q, K, n, where=None, params=()):
        """Hybrid search: the K nearest neighbours of q among the assets whose attributes
        satisfy the SQL condition `where`, e.g. where="category = ? AND year >= ?"."""
        if where and self.choose_plan(n, where, params) == "pre-filter":
            return self.prefilter(q, K, where, params)
        return self.ann(q, K, n, where, params)

    # ---- updates ----

    def upsert(self, asset_ids, vectors, categories, years):
        """Insert assets, replacing those that exist. New vectors go to the delta-store."""
        vectors = np.asarray(vectors, dtype=np.float32)
        with self.con:  # one transaction
            self._delete(asset_ids)
            self.con.executemany("INSERT INTO vectors VALUES (?, ?, ?)",
                                 ((DELTA, a, x.tobytes()) for a, x in zip(asset_ids, vectors)))
            self.con.executemany("INSERT INTO attributes VALUES (?, ?, ?)",
                                 zip(asset_ids, categories, years))

    def delete(self, asset_ids):
        with self.con:  # one transaction
            self._delete(asset_ids)

    def _delete(self, asset_ids):
        ids = [(a,) for a in asset_ids]
        self.con.executemany(
            "UPDATE centroids SET size = size - 1 WHERE partition_id ="
            " (SELECT partition_id FROM vectors WHERE asset_id = ?)", ids)
        self.con.executemany("DELETE FROM vectors WHERE asset_id = ?", ids)
        self.con.executemany("DELETE FROM attributes WHERE asset_id = ?", ids)

    # ---- index maintenance ----

    def build(self, s=4096, n=100, lam=0.1):
        """(Re)build the IVF index: cluster all vectors, store centroids and partition ids."""
        C, P = clustering.cluster(self, TARGET_SIZE, s, n, lam)
        sizes = np.bincount(list(P.values()), minlength=len(C)).tolist()
        with self.con:  # one transaction
            self.con.execute("DELETE FROM centroids")
            self.con.executemany("INSERT INTO centroids VALUES (?, ?, ?)",
                                 [(c, C[c].tobytes(), sizes[c]) for c in range(len(C))])
            self.con.executemany("UPDATE vectors SET partition_id = ? WHERE asset_id = ?",
                                 [(c, a) for a, c in P.items()])
        self.con.execute("VACUUM")  # rewrite the file so every partition is contiguous on disk
        self.centroids = C

    def flush_delta(self):
        """Move every delta-store vector into the partition with the nearest centroid,
        and shift that centroid so it stays the mean of its partition (paper section 3.6)."""
        ids, V = self.Scan([DELTA])
        if not ids or len(self.centroids) == 0:
            return
        C = self.centroids.copy()
        sizes = [size for (size,) in self.con.execute("SELECT size FROM centroids ORDER BY partition_id")]
        P = clustering.g(C, V).tolist()  # nearest centroid for every delta vector
        for x, c in zip(V, P):
            sizes[c] += 1
            C[c] += (x - C[c]) / sizes[c]  # running mean
        with self.con:  # one transaction
            self.con.executemany("UPDATE vectors SET partition_id = ? WHERE asset_id = ?", zip(P, ids))
            self.con.executemany("UPDATE centroids SET centroid = ?, size = ? WHERE partition_id = ?",
                                 [(C[c].tobytes(), sizes[c], c) for c in set(P)])
        self.centroids = C

    def needs_rebuild(self, growth=1.5):
        """Index monitor: true once the average partition is `growth` times its size at build.
        A build makes N // TARGET_SIZE partitions, so that size is TARGET_SIZE."""
        avg = self.con.execute("SELECT AVG(size) FROM centroids").fetchone()[0]
        return avg is not None and avg > growth * TARGET_SIZE
