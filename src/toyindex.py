"""Toy index helpers (toy illustration on synthetic data, standard library only).

Everything here is a deliberately small miniature: clustered Gaussian vectors,
a plain per-vector uniform scalar quantizer, a brute-force k-NN graph and a
greedy beam search. The quantizer is a generic textbook code chosen for the
toy. It is not the scheme described in any paper and not a model of any
production system.

An encoded set is a tuple (vecs, n2, scale):
  vecs  : list of vectors or integer codes
  n2    : exact squared length of each original vector (one stored float)
  scale : factor so that scale[i] * scale[j] * <vecs[i], vecs[j]> estimates
          the inner product of the original vectors
"""
import heapq
import math
import random
from operator import mul


def dot(a, b):
    """Inner product of two equal-length sequences."""
    return sum(map(mul, a, b))


def make_data(n, nq, d, n_clusters, seed):
    """Clustered synthetic vectors. A few coordinates carry most of the spread."""
    rng = random.Random(seed)
    centers = [[rng.gauss(0.0, 1.0) for _ in range(d)] for _ in range(n_clusters)]
    heavy = max(1, d // 8)
    spread = [1.2 if i < heavy else 0.35 for i in range(d)]

    def sample():
        c = centers[rng.randrange(n_clusters)]
        return [c[i] + spread[i] * rng.gauss(0.0, 1.0) for i in range(d)]

    base = [sample() for _ in range(n)]
    queries = [sample() for _ in range(nq)]
    return base, queries


def random_rotation(d, rng):
    """Random orthonormal matrix (as rows) via Gram-Schmidt on Gaussian rows."""
    rows = []
    while len(rows) < d:
        v = [rng.gauss(0.0, 1.0) for _ in range(d)]
        for r in rows:
            p = dot(v, r)
            v = [a - p * b for a, b in zip(v, r)]
        nrm = math.sqrt(dot(v, v))
        if nrm > 1e-8:
            rows.append([a / nrm for a in v])
    return rows


def center_and_rotate(vectors, mean, rot):
    """Subtract the mean, then rotate. Distances are unchanged by both steps."""
    out = []
    for v in vectors:
        c = [x - m for x, m in zip(v, mean)]
        out.append([dot(r, c) for r in rot])
    return out


def encode_float(vectors):
    """Full precision 'encoding': the vectors themselves, scale 1."""
    return vectors, [dot(v, v) for v in vectors], [1.0] * len(vectors)


def quantize(x, bits):
    """Per-vector uniform scalar code with 2**bits levels on [-max|x|, max|x|].

    Levels sit at bin centers and are returned as odd integers, so the code
    for 1 bit is simply the sign pattern. The absolute scale is dropped
    because encode_quantized rescales by the stored vector length.
    """
    levels = 2 ** bits
    m = max(abs(v) for v in x) or 1.0
    step = 2.0 * m / levels
    code = []
    for v in x:
        i = int((v + m) / step)
        if i >= levels:
            i = levels - 1
        code.append(2 * i - (levels - 1))
    return code


def encode_quantized(vectors, bits):
    """Quantize every vector. Keep its exact length as one float.

    The estimated inner product of two vectors is |x| |y| times the cosine
    between their codes, so both sides of every distance are quantized.
    """
    codes, n2, scale = [], [], []
    for v in vectors:
        c = quantize(v, bits)
        nv = dot(v, v)
        nc = dot(c, c)  # always > 0 because codes are odd integers
        codes.append(c)
        n2.append(nv)
        scale.append(math.sqrt(nv / nc))
    return codes, n2, scale


def bytes_per_vector(d, bits):
    """Stored bytes: d*bits/8 code bytes plus one float32 length (or 4*d)."""
    if bits is None:
        return float(4 * d)
    return d * bits / 8.0 + 4.0


def knn_lists(enc, k):
    """Brute-force k nearest neighbors of every point using the encoding."""
    vecs, n2, sc = enc
    n = len(vecs)
    idx = range(n)
    out = []
    for i in idx:
        vi, ni, si2 = vecs[i], n2[i], 2.0 * sc[i]
        d = [ni + n2[j] - si2 * sc[j] * sum(map(mul, vi, vecs[j])) for j in idx]
        d[i] = math.inf
        out.append(heapq.nsmallest(k, idx, key=d.__getitem__))
    return out


def neighbor_overlap(knn, exact_knn):
    """Mean fraction of each node's exact k neighbors that the graph kept."""
    total = 0.0
    for a, b in zip(knn, exact_knn):
        total += len(set(a) & set(b)) / len(b)
    return total / len(knn)


def random_edges(n, m, rng):
    """m random long-range edges per node. Shared by every variant."""
    out = []
    for i in range(n):
        picks = []
        while len(picks) < m:
            j = rng.randrange(n)
            if j != i:
                picks.append(j)
        out.append(picks)
    return out


def build_graph(knn, extra):
    """Undirected search graph: k-NN edges, their reverses, plus fixed extras."""
    adj = [set(a) | set(b) for a, b in zip(knn, extra)]
    for i, nbrs in enumerate(knn):
        for j in nbrs:
            adj[j].add(i)
    return [sorted(s) for s in adj]


def brute_topk(enc, q, k):
    """Exact top-k for a full precision query against an encoding."""
    vecs, n2, _ = enc
    qn = dot(q, q)
    d = [qn + n2[j] - 2.0 * dot(q, vecs[j]) for j in range(len(vecs))]
    return heapq.nsmallest(k, range(len(vecs)), key=d.__getitem__)


def beam_search(graph, enc, q, entries, ef, k):
    """Greedy best-first beam search with beam width ef. Returns (top k, evals)."""
    vecs, n2, _ = enc
    qn = dot(q, q)

    def dist(j):
        return qn + n2[j] - 2.0 * dot(q, vecs[j])

    visited = set(entries)
    cand, best = [], []  # best is a max-heap via negative distances
    for e in entries:
        de = dist(e)
        heapq.heappush(cand, (de, e))
        heapq.heappush(best, (-de, e))
    while len(best) > ef:
        heapq.heappop(best)
    evals = len(entries)
    while cand:
        du, u = heapq.heappop(cand)
        if len(best) >= ef and du > -best[0][0]:
            break
        for v in graph[u]:
            if v in visited:
                continue
            visited.add(v)
            dv = dist(v)
            evals += 1
            if len(best) < ef or dv < -best[0][0]:
                heapq.heappush(cand, (dv, v))
                heapq.heappush(best, (-dv, v))
                if len(best) > ef:
                    heapq.heappop(best)
    top = sorted((-nd, j) for nd, j in best)[:k]
    return [j for _, j in top], evals


def search_recall(graph, enc, queries, truth, entries, ef, k):
    """Mean recall at k and mean distance evaluations per query."""
    hits, evals = 0.0, 0
    for q, t in zip(queries, truth):
        found, e = beam_search(graph, enc, q, entries, ef, k)
        hits += len(set(found) & set(t)) / k
        evals += e
    return hits / len(queries), evals / len(queries)
