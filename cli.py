"""Command line for the demo.

  uv run cli.py search "graph neural networks" --cat cs.LG --since 2024 --exact
  uv run cli.py add "A title" "An abstract ..." --cat cs.DB --year 2026
  uv run cli.py flush
"""
import argparse
import time

import embed
from vectordb import DELTA, VectorDB

parser = argparse.ArgumentParser()
commands = parser.add_subparsers(dest="command", required=True)
s = commands.add_parser("search")
s.add_argument("text")
s.add_argument("--cat", help="primary category, e.g. cs.DB")
s.add_argument("--since", type=int, help="first year")
s.add_argument("--until", type=int, help="last year")
s.add_argument("-k", type=int, default=10, help="number of results")
s.add_argument("-n", type=int, default=50, help="partitions to scan")
s.add_argument("--exact", action="store_true", help="also run the exact search and compare")
a = commands.add_parser("add")
a.add_argument("title")
a.add_argument("abstract")
a.add_argument("--cat", required=True)
a.add_argument("--year", type=int, required=True)
commands.add_parser("flush")
args = parser.parse_args()

db = VectorDB("data/arxiv.db")


def in_delta():
    return db.con.execute("SELECT COUNT(*) FROM vectors WHERE partition_id = ?", (DELTA,)).fetchone()[0]


if args.command == "search":
    q = embed.embed(embed.load(), [args.text])[0]

    # The filter is a SQL condition over the attributes, built from the options.
    conditions = {"category = ?": args.cat, "year >= ?": args.since, "year <= ?": args.until}
    where = " AND ".join(c for c, value in conditions.items() if value is not None) or None
    params = [value for value in conditions.values() if value is not None]

    plan = db.choose_plan(args.n, where, params) if where else "ann, no filter"
    start = time.perf_counter()
    results = db.search(q, args.k, args.n, where, params)
    ms = (time.perf_counter() - start) * 1000
    print(f"plan: {plan} | {ms:.1f} ms | {len(db):,} vectors, {in_delta()} in the delta-store")

    if args.exact:
        start = time.perf_counter()
        exact = db.prefilter(q, args.k, where, params) if where else db.knn(q, args.k)
        exact_ms = (time.perf_counter() - start) * 1000
        found = len({i for i, _ in results} & {i for i, _ in exact})
        print(f"exact search: {exact_ms:.1f} ms | the plan above found {found} of its {len(exact)} results")

    for asset_id, d in results:
        title, category, year = db.con.execute(
            "SELECT title, category, year FROM papers JOIN attributes ON asset_id = paper_id"
            " WHERE paper_id = ?", (asset_id,)).fetchone()
        print(f"  {d:.3f}  {year}  {category:8}  {title[:90]}")

if args.command == "add":
    vector = embed.embed(embed.load(), [args.title + " " + args.abstract])
    with db.con:
        paper_id = db.con.execute("SELECT MAX(paper_id) + 1 FROM papers").fetchone()[0]
        db.con.execute("INSERT INTO papers VALUES (?, ?, ?, ?)",
                       (paper_id, f"demo.{paper_id}", args.title, args.abstract))
    db.upsert([paper_id], vector, [args.cat], [args.year])
    print(f"added paper {paper_id}; the delta-store now holds {in_delta()}")

if args.command == "flush":
    before = in_delta()
    db.flush_delta()
    print(f"flushed {before} from the delta-store into the nearest partitions")
    print("rebuild needed:", db.needs_rebuild())
