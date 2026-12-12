# Bit budget sweep for a toy k-NN graph built from quantized vectors

A small sweep over bits per dimension showing how many true neighbors a toy k-NN graph keeps when it is built only from distances between two quantized vectors, and how many bytes each vector costs. Search recall is also reported, but it is saturated at this toy scale.

Inspired by Tian et al., UBASE: An AI Search Engine for Trillion-Scale Vector Data Management at ByteDance (arXiv:2608.30607). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/quantized-knn-graph-bit-sweep-0607/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Neighbor recall, graph from 1-bit codes | 0.5019 |
| Neighbor recall, graph from 2-bit codes | 0.6033 |
| Neighbor recall, graph from 4-bit codes | 0.8866 |
| Neighbor recall, graph from 8-bit codes | 0.9896 |
| Search recall at 10, 1-bit graph | 0.98 |
| Search recall at 10, 2-bit graph | 0.99 |
| Search recall at 10, 4-bit graph | 0.99 |
| Search recall at 10, 8-bit graph | 0.99 |
| Search recall at 10, full precision graph | 0.99 |
| Stored size per vector at 1 bit (bytes) | 10.0 |
| Stored size per vector at 4 bits (bytes) | 28.0 |
| Stored size per vector, full precision (bytes) | 192.0 |

- At 1 bit per dimension (10.0 bytes per vector), the graph built only from quantized distances kept 0.502 of the exact 10 neighbors. That rose to 0.603 at 2 bits, 0.887 at 4 bits (28.0 bytes) and 0.990 at 8 bits, compared with 192.0 bytes at full precision.
- Search recall at 10 was 0.980 at 1 bit and 0.990 from 2 bits up. This flatness is a saturation effect of the toy setup and should not be read as evidence that coarse codes are harmless for graph building.
- Search used exact distances, so the quantized codes affected only which edges the graph kept, not the distances computed during search.
- Distance evaluations per query stayed between 131.8 and 135.6 across all budgets. That is a large share of the 800 base vectors, which is part of why search recall is saturated.

## Limits

- This is a toy illustration on 800 clustered synthetic vectors from one fixed seed. It does not use the paper's data, and the results may not hold on real datasets.
- It uses a plain per-vector uniform scalar code, not the method from the paper, so it does not test their approach.
- Search recall is saturated at this scale (800 vectors, beam width 20, about 132 distances computed per query, and the same reverse edges and 2 random edges added to every graph). It hides most of the loss in neighbor quality. Testing that would need more vectors, a smaller beam and fewer added edges.
- Search used exact distances. A system that also searches with quantized distances could behave differently.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
