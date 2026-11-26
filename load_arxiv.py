"""Build data/arxiv.db from the Kaggle arXiv snapshot.

Slice: 200,000 random cs.* / stat.ML papers, of which 1,000 are held out as queries.
Run:   uv run load_arxiv.py
"""
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

import embed
from vectordb import VectorDB

JSON_PATH = "data/arxiv-metadata-oai-snapshot.json"
DB_PATH = "data/arxiv.db"
SLICE, QUERIES = 200_000, 1_000


def clean(text):
    return " ".join(text.split())  # the snapshot has line breaks inside titles and abstracts


def text(p):
    return p["title"] + " " + p["abstract"]


def papers():
    """Stream the snapshot line by line; yield every cs.* / stat.ML paper."""
    with open(JSON_PATH, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            category = p["categories"].split()[0]  # primary category
            if category.startswith("cs.") or category == "stat.ML":
                yield {
                    "arxiv_id": p["id"],
                    "title": clean(p["title"]),
                    "abstract": clean(p["abstract"]),
                    "category": category,
                    "year": int(p["versions"][0]["created"].split()[3]),  # "Mon, 2 Apr 2007 19:18:42 GMT"
                }


random.seed(0)

# Pass 1: the year of every matching paper. Pass 2: keep a random SLICE of them.
years = [p["year"] for p in papers()]
chosen = set(random.sample(range(len(years)), SLICE))
sample = [p for i, p in enumerate(papers()) if i in chosen]

all_years, slice_years = Counter(years), Counter(p["year"] for p in sample)
print("year     all   slice")
for y in sorted(all_years):
    print(f"{y} {all_years[y]:7,} {slice_years[y]:7,}")
print(f"{len(years):,} matching papers. The {SLICE:,} most recent would only go back to {sorted(years)[-SLICE]}.")

# Hold out the queries, embed everything.
random.shuffle(sample)
queries, sample = sample[:QUERIES], sample[QUERIES:]
model = embed.fit([text(p) for p in sample])
X = embed.embed(model, [text(p) for p in sample])
np.save("data/queries.npy", embed.embed(model, [text(p) for p in queries]))

# Write the database: papers (text, for display) and the vectors with their attributes.
for suffix in ("", "-wal", "-shm"):
    Path(DB_PATH + suffix).unlink(missing_ok=True)  # always start from an empty database
db = VectorDB(DB_PATH)
db.con.execute("""CREATE TABLE papers (
  paper_id INTEGER PRIMARY KEY,
  arxiv_id TEXT UNIQUE NOT NULL,
  title    TEXT NOT NULL,
  abstract TEXT NOT NULL)""")
ids = list(range(1, len(sample) + 1))
with db.con:
    db.con.executemany("INSERT INTO papers VALUES (?, ?, ?, ?)",
                       [(i, p["arxiv_id"], p["title"], p["abstract"]) for i, p in zip(ids, sample)])
db.upsert(ids, X, [p["category"] for p in sample], [p["year"] for p in sample])  # all into the delta-store

norms = np.linalg.norm(X, axis=1)
print(f"\n{len(db):,} vectors of dimension {X.shape[1]}, norms {norms.min():.4f} to {norms.max():.4f}")
print("largest categories:", Counter(p["category"] for p in sample).most_common(6))
print(f"database: {Path(DB_PATH).stat().st_size / 1e6:.0f} MB")
