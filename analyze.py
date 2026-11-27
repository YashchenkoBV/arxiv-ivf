"""What the index learned: partition sizes, category purity, top terms.  Run: uv run analyze.py"""
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import clustering
import embed
from vectordb import TARGET_SIZE, VectorDB

db = VectorDB("data/arxiv.db")

# 1. Partition sizes: the index as built (with the balance penalty) against plain k-means.
balanced = [size for (size,) in db.con.execute("SELECT size FROM centroids")]
C, P = clustering.cluster(db, TARGET_SIZE, s=4096, n=100, lam=0)
plain = np.bincount(list(P.values()), minlength=len(C))
bins = np.arange(0, max(plain) + 20, 20)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(plain, bins, histtype="step", lw=2, color="#84b9f3", label=f"plain k-means (std {np.std(plain):.0f})")
ax.hist(balanced, bins, histtype="step", lw=2, color="#1b64be", label=f"balance penalty (std {np.std(balanced):.0f})")
ax.axvline(TARGET_SIZE, color="#c2c2c2", lw=1)
ax.set(xlabel="vectors in a partition", ylabel="number of partitions",
       title=f"Partition sizes, target {TARGET_SIZE}")
ax.grid(color="#e7e7e7")
ax.set_axisbelow(True)
ax.legend(frameon=False)
Path("plots").mkdir(exist_ok=True)
fig.savefig("plots/partition_sizes.png", dpi=150, bbox_inches="tight")
print(f"partition size std: {np.std(plain):.0f} plain k-means, {np.std(balanced):.0f} with the penalty")

# 2. Category purity: the share of a partition that belongs to its most common category.
categories = defaultdict(Counter)
for partition, category, count in db.con.execute(
        "SELECT partition_id, category, COUNT(*) FROM vectors JOIN attributes USING (asset_id)"
        " WHERE partition_id >= 0 GROUP BY partition_id, category"):
    categories[partition][category] = count
purity = {p: max(c.values()) / sum(c.values()) for p, c in categories.items()}
overall = Counter()
for c in categories.values():
    overall += c
print(f"mean category purity: {np.mean(list(purity.values())):.2f} "
      f"(a random split would give {max(overall.values()) / sum(overall.values()):.2f})")

# 3. Top terms: a centroid is a point in SVD space; map it back to the vocabulary.
model = embed.load()
terms = model["tfidfvectorizer"].get_feature_names_out()
components = model["truncatedsvd"].components_  # 256 x vocabulary
print("\npartition  size  main category   top terms")
for p in np.random.default_rng(0).choice(len(db.centroids), 12, replace=False):
    top = np.argsort(-(db.centroids[p] @ components))[:7]
    category = categories[p].most_common(1)[0][0] if categories[p] else "-"
    print(f"{p:9}  {sum(categories[p].values()):4}  {category:8} {purity.get(p, 0):4.0%}   {', '.join(terms[top])}")
