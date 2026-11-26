"""Disk-based vector database on SQLite with an IVF index (after MicroNN, arXiv:2504.05573)."""
import sqlite3

import numpy as np

import clustering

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
    return np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(blobs), -1)


def top_k(ids, d, k):
    """The k smallest distances as [(asset_id, distance), ...], nearest first."""
    best = np.argpartition(d, k - 1)[:k]
    best = best[np.argsort(d[best])]
    return [(ids[i], float(d[i])) for i in best]


class VectorDB:
    def __init__(self, path):
        self.con = sqlite3.connect(path)
        self.con.execute("PRAGMA page_size = 16384")  # a 1 KB vector fits inside a B-tree page
        self.con.execute("PRAGMA journal_mode = WAL")
        self.con.executescript(SCHEMA)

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

    # ---- index ----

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

    # ---- search ----

    def knn(self, q, k):
        """Exact K nearest neighbours: scan every vector."""
        ids, d = [], []
        for batch_ids, M in self.batches():
            ids += batch_ids
            d.append(2 - 2 * (M @ q))  # squared L2 distance between unit vectors
        return top_k(ids, np.concatenate(d), k)
