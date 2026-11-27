"""Benchmarks. Run one part by name:  uv run bench.py exact | build | recall | updates | memory"""
import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import clustering
from vectordb import TARGET_SIZE, FindNearestCentroids, VectorDB, to_matrix

K = 10                                # recall@10
LAMS = (0, 0.1, 0.3, 1)               # balance penalties to compare (0 = plain k-means)
NS = (1, 2, 5, 10, 20, 50, 100, 200)  # numbers of partitions to scan
LAM = 0.3                             # penalty of the real index, chosen from `recall`
N = 50                                # partitions scanned in `hybrid`, `updates`, `memory`, chosen from `recall`
FILTERS = (                           # (where, params) for `hybrid`, from common to rare
    ("year >= ?", (2024,)),
    ("category = ?", ("cs.CV",)),
    ("year <= ?", (2010,)),
    ("category = ?", ("cs.DB",)),
    ("year <= ?", (2005,)),
    ("(category = ? OR category = ?) AND year <= ?", ("cs.CV", "cs.LG", 2012)),
)
db = VectorDB("data/arxiv.db")
Q = np.load("data/queries.npy")       # the 1,000 held-out papers, embedded


def ground_truth(vdb, queries, where="1", params=()):
    """Exact top-K ids of every query among the vectors that satisfy `where` (default: all),
    by brute force over those vectors held in memory."""
    rows = vdb.con.execute("SELECT asset_id, vector FROM vectors JOIN attributes USING (asset_id)"
                           f" WHERE {where}", params).fetchall()
    ids, M = np.array([r[0] for r in rows]), to_matrix([r[1] for r in rows])
    return [ids[np.argsort(-(M @ q))[:K]] for q in queries]  # largest dot = nearest


def recall(results, truth):
    """Mean share of the true top-K ids that a search returned."""
    return np.mean([len({a for a, _ in r} & set(t)) / len(t) for r, t in zip(results, truth)])


def measure(vdb, queries, truth, n):
    """Recall@K and mean latency in ms of ANN search scanning n partitions."""
    start = time.perf_counter()
    results = [vdb.ann(q, K, n) for q in queries]
    ms = (time.perf_counter() - start) / len(queries) * 1000
    return recall(results, truth), ms


def exact():
    """Save the ground truth that everything later is tested against; check db.knn against it."""
    truth = ground_truth(db, Q)
    np.save("data/truth.npy", truth)

    start = time.perf_counter()
    results = [db.knn(q, K) for q in Q[:20]]
    ms = (time.perf_counter() - start) / 20 * 1000
    print(f"db.knn vs brute force: recall {recall(results, truth):.3f} (expect 1.000), {ms:.0f} ms per query")

    # Two stored papers and their nearest neighbours: the first hit is the paper itself.
    for q in db.sample(2):
        print()
        for asset_id, d in db.knn(q, 4):
            title = db.con.execute("SELECT title FROM papers WHERE paper_id = ?", (asset_id,)).fetchone()[0]
            print(f"  {d:.3f}  {title[:90]}")


def build():
    """Partition balance for every penalty in LAMS, then build the index with LAM."""
    for lam in LAMS:
        C, P = clustering.cluster(db, TARGET_SIZE, s=4096, n=100, lam=lam)
        sizes = np.bincount(list(P.values()), minlength=len(C))
        print(f"lam {lam:<4}: {len(C)} partitions, size std {sizes.std():.0f}, "
              f"max {sizes.max()}, empty {(sizes == 0).sum()}")

    start = time.perf_counter()
    db.build(lam=LAM)
    print(f"\nbuilt with lam {LAM} in {time.perf_counter() - start:.0f} s")
    plan = db.con.execute("EXPLAIN QUERY PLAN SELECT asset_id, vector FROM vectors"
                          " WHERE partition_id IN (0, 1, -1)").fetchall()
    print("partition scan plan:", plan[0][3])


def recall_curve():
    """ANN recall, latency and vectors scanned for every penalty in LAMS and every n in NS.
    Saves plots/recall.png and leaves the index built with LAM."""
    truth = np.load("data/truth.npy")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    blues = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")  # light to dark = weak to strong penalty
    for lam, color in zip(LAMS, blues):
        db.build(lam=lam)
        sizes = np.array([s for (s,) in db.con.execute("SELECT size FROM centroids ORDER BY partition_id")])
        print(f"\nlam {lam}: partition size std {sizes.std():.0f}, max {sizes.max()}")
        print("    n  recall@10  ms/query  vectors scanned")
        recalls, times = [], []
        for n in NS:
            r, ms = measure(db, Q, truth, n)
            scanned = np.mean([sizes[FindNearestCentroids(db.centroids, q, n)].sum() for q in Q])
            print(f"{n:5d}  {r:9.3f}  {ms:8.2f}  {scanned:15,.0f}")
            recalls.append(r)
            times.append(ms)
        left.plot(NS, recalls, color=color, lw=2, marker="o", ms=6, label=f"λ = {lam}")
        right.plot(times, recalls, color=color, lw=2, marker="o", ms=6)
    left.set(xscale="log", xlabel="partitions scanned, n", ylabel="recall@10")
    right.set(xscale="log", xlabel="ms per query", ylabel="recall@10")
    for ax in (left, right):
        ax.grid(color="#e7e7e7")
        ax.set_axisbelow(True)
    left.legend(title="balance penalty", frameon=False)
    fig.suptitle(f"ANN search over {len(db):,} vectors, {len(Q):,} queries")
    Path("plots").mkdir(exist_ok=True)
    fig.savefig("plots/recall.png", dpi=150, bbox_inches="tight")
    db.build(lam=LAM)


def hybrid():
    """Filtered search (paper section 3.5): for every filter in FILTERS, the plan the
    optimizer picks at n = N, then recall@10 and latency of BOTH plans."""
    queries = Q[:100]
    print(f"n = {N}, {len(queries)} queries, each cell is recall@10 / ms per query")
    print(f"{'filter':56} matches  optimizer    pre-filter      post-filter")
    for where, params in FILTERS:
        truth = ground_truth(db, queries, where, params)
        matches = db.con.execute(f"SELECT COUNT(*) FROM attributes WHERE {where}", params).fetchone()[0]
        line = f"{where.replace('?', '{}').format(*params):56} {matches:7,}  {db.choose_plan(N, where, params):11}"
        for plan in (lambda q: db.prefilter(q, K, where, params), lambda q: db.ann(q, K, N, where, params)):
            start = time.perf_counter()
            results = [plan(q) for q in queries]
            ms = (time.perf_counter() - start) / len(queries) * 1000
            line += f"  {recall(results, truth):.3f} / {ms:6.2f}"
        print(line)


def updates():
    """Streaming inserts (paper section 4.3.4), on a copy of the database.
    Build the index on 120k vectors, then insert the other 79k in batches of 10k.
    After every batch: recall and latency with the batch in the delta-store, then after
    flush_delta, then after a rebuild if the index monitor asks for one."""
    for suffix in ("", "-wal", "-shm"):
        Path("data/updates.db" + suffix).unlink(missing_ok=True)
    db.con.execute("VACUUM INTO 'data/updates.db'")  # a consistent copy, made by SQLite
    udb = VectorDB("data/updates.db")

    rows = udb.con.execute("SELECT asset_id, vector, category, year FROM vectors"
                           " JOIN attributes USING (asset_id) ORDER BY random() LIMIT 79000").fetchall()
    ids, V = [r[0] for r in rows], to_matrix([r[1] for r in rows])
    categories, years = [r[2] for r in rows], [r[3] for r in rows]
    udb.delete(ids)
    udb.build(lam=LAM)

    queries = Q[:200]
    print(f"n = {N}, {len(queries)} queries, each cell is recall@10 / ms per query")
    print("vectors  avg partition   in delta-store   after flush     after rebuild")
    for i in range(0, len(ids), 10_000):
        batch = slice(i, i + 10_000)
        udb.upsert(ids[batch], V[batch], categories[batch], years[batch])
        truth = ground_truth(udb, queries)
        in_delta = measure(udb, queries, truth, N)
        udb.flush_delta()
        flushed = measure(udb, queries, truth, N)
        avg = udb.con.execute("SELECT AVG(size) FROM centroids").fetchone()[0]
        line = f"{len(udb):7,}  {avg:13.0f}   {in_delta[0]:.3f} / {in_delta[1]:5.2f}    {flushed[0]:.3f} / {flushed[1]:5.2f}"
        if udb.needs_rebuild():
            udb.build(lam=LAM)
            rebuilt = measure(udb, queries, truth, N)
            line += f"   {rebuilt[0]:.3f} / {rebuilt[1]:5.2f}"
        print(line)


def memory():
    """Peak memory allocated during one query, as seen by Python (numpy arrays and row data).
    SQLite's own page cache is not counted; it is capped at 2 MB by default."""
    searches = {
        "exact, all vectors in memory": lambda: ground_truth(db, Q[:1]),
        "exact, db.knn": lambda: db.knn(Q[0], K),
        f"ann, n = {N}": lambda: db.ann(Q[0], K, N),
    }
    print(f"database file: {Path('data/arxiv.db').stat().st_size / 1e6:.0f} MB, "
          f"centroids kept in memory: {db.centroids.nbytes / 1e6:.1f} MB")
    for name, search in searches.items():
        tracemalloc.start()
        search()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(f"{name:30} {peak / 1e6:7.1f} MB")


{"exact": exact, "build": build, "recall": recall_curve, "hybrid": hybrid, "updates": updates,
 "memory": memory}[sys.argv[1]]()
