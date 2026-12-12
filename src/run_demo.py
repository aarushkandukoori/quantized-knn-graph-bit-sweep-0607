"""Entry point for the toy demo (toy illustration on synthetic data).

Inspired by Tian et al., UBASE: An AI Search Engine for Trillion-Scale Vector
Data Management at ByteDance (arXiv:2608.30607).

Question asked in miniature: if a k-NN graph is built only from distances
where BOTH vectors are quantized, how many bits per dimension does this toy
need before the graph, and a search over it, look like the full precision
version? Every size, seed and budget below is the toy's own choice.

Run from the repo root:  python3 src/run_demo.py
Needs only Python 3 and the standard library (matplotlib is optional).
"""
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import toyindex as ti  # noqa: E402
from plotting import save_figure  # noqa: E402

SEED = 20261212
N_BASE = 800          # base vectors in the toy segment
N_QUERY = 100         # held-out queries
DIM = 48              # vector dimension
N_CLUSTERS = 16       # synthetic clusters
K_GRAPH = 10          # out-degree of the k-NN graph
N_RANDOM_EDGES = 2    # fixed random long-range edges per node (same for all)
N_ENTRIES = 4         # fixed search entry points (same for all)
EF = 20               # beam width of the greedy search
K_EVAL = 10           # recall at 10
BITS = [1, 2, 3, 4, 6, 8]
JSON_BITS = [1, 2, 4, 8]


def main():
    """Run the bit sweep, print a summary, write results.json and figure.png."""
    t0 = time.time()
    out_dir = os.path.join(ROOT, "results")
    os.makedirs(out_dir, exist_ok=True)

    # 1. Synthetic data, centered with the base mean, then one random rotation.
    base, queries = ti.make_data(N_BASE, N_QUERY, DIM, N_CLUSTERS, SEED)
    mean = [sum(col) / N_BASE for col in zip(*base)]
    rot = ti.random_rotation(DIM, random.Random(SEED + 1))
    base_r = ti.center_and_rotate(base, mean, rot)
    query_r = ti.center_and_rotate(queries, mean, rot)

    # 2. Exact references: full precision k-NN lists and query ground truth.
    exact = ti.encode_float(base_r)
    exact_knn = ti.knn_lists(exact, K_GRAPH)
    extra = ti.random_edges(N_BASE, N_RANDOM_EDGES, random.Random(SEED + 2))
    entries = random.Random(SEED + 3).sample(range(N_BASE), N_ENTRIES)
    truth = [ti.brute_topk(exact, q, K_EVAL) for q in query_r]

    # 3. Sweep: build the graph from code-to-code distances at each bit budget.
    #    Search always uses exact distances, so only the graph differs.
    rows = []
    for bits in BITS + [None]:
        if bits is None:
            knn = exact_knn
        else:
            knn = ti.knn_lists(ti.encode_quantized(base_r, bits), K_GRAPH)
        graph = ti.build_graph(knn, extra)
        s_rec, evals = ti.search_recall(graph, exact, query_r, truth,
                                        entries, EF, K_EVAL)
        rows.append({
            "label": "f32" if bits is None else str(bits),
            "graph_recall": ti.neighbor_overlap(knn, exact_knn),
            "search_recall": s_rec,
            "evals": evals,
            "bytes": ti.bytes_per_vector(DIM, bits),
        })

    # 4. Plain-text summary.
    print("Toy illustration on synthetic data "
          "(inspired by Tian et al., arXiv:2608.30607)")
    print(f"{N_BASE} base vectors, {N_QUERY} queries, dim {DIM}, "
          f"{K_GRAPH}-NN graph, beam width {EF}")
    print("bits  bytes/vec  neighbor_recall  search_recall@10  dist_evals/query")
    for r in rows:
        print(f"{r['label']:>4}  {r['bytes']:9.1f}  {r['graph_recall']:15.3f}"
              f"  {r['search_recall']:16.3f}  {r['evals']:16.1f}")

    # 5. Flat results.json (12 keys).
    by = {r["label"]: r for r in rows}
    results = {}
    for b in JSON_BITS:
        results[f"graph_recall_{b}b"] = round(by[str(b)]["graph_recall"], 4)
    for b in JSON_BITS:
        results[f"search_recall_{b}b"] = round(by[str(b)]["search_recall"], 4)
    results["search_recall_f32"] = round(by["f32"]["search_recall"], 4)
    results["bytes_1b"] = by["1"]["bytes"]
    results["bytes_4b"] = by["4"]["bytes"]
    results["bytes_f32"] = by["f32"]["bytes"]
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # 6. Figure.
    backend = save_figure(
        os.path.join(out_dir, "figure.png"),
        [r["label"] for r in rows],
        [("k-NN graph neighbor recall", [r["graph_recall"] for r in rows]),
         ("search recall at 10", [r["search_recall"] for r in rows])],
        [r["bytes"] for r in rows],
        "Toy k-NN graph built from quantized distances (synthetic data)",
    )
    print(f"wrote results/results.json and results/figure.png ({backend})")
    print(f"elapsed {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
