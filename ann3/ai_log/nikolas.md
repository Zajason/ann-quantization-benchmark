### Q: What is a vector embedding, and why does finding similar items become a nearest-neighbor problem?

**Embeddings.** An embedding is a list of numbers that a model produces to represent an item
(an image patch, a word, a sentence). Each number is a coordinate, so the item becomes a point
in a high-dimensional space: 128 dimensions for SIFT, 100 for GloVe and 384 for Yahoo MiniLM
in this project. Models are built so that similar items land close together: "how do I cook
pasta?" and "pasta recipe" are nearby points, "car insurance quote" is far away. Single
numbers mean nothing on their own; meaning lies in the position relative to other points.

- **SIFT:** descriptors of image patches; similar-looking patches give nearby vectors.
- **GloVe:** word vectors learned from co-occurrence; "king" lies near "queen".
- **Yahoo MiniLM:** a neural model mapping whole questions/answers to 384 numbers.

**Similarity as nearest-neighbor search.** Once items are points, "find similar items" is
geometry: embed the query with the same model, measure its distance to the stored vectors,
and return the k closest (k = 10 here, hence recall@10). The distance is either L2
(straight-line, used for SIFT) or inner product / cosine (direction, used for GloVe and Yahoo
after normalization). This k-nearest-neighbor (k-NN) search underlies search engines,
recommenders and retrieval-augmented chatbots.

**Why approximate search.** Exact search (the Flat index) compares the query with every
vector: for 1M vectors of 384 dimensions, about 384 million multiply-adds per query, with all
vectors kept in RAM as 4-byte floats. It always finds the true neighbors (recall 1.000) but is
slow: about 2,250 queries/s on the 100k SIFT subset. Approximate nearest-neighbor (ANN)
methods trade a little recall for large gains: graph indexes such as HNSW skip most
comparisons, and quantization (SQ, PQ, binary, RaBitQ) shrinks each vector so it uses less
memory and compares faster. The project measures this trade-off.

**What I learned:** embeddings turn similarity into distance, so similarity search is k-NN
search, and ANN methods trade some recall for speed and memory.


### Q: What does recall@10 measure, and why should exact Flat search give exactly 1.0?

**Definition.** For each query, the dataset ships the true nearest neighbors (the ground
truth), computed by brute force. Recall@10 asks: of the true 10 nearest neighbors, how many
are in the 10 results the index returned? It is averaged over all queries:

recall@10 = (1 / Q) * sum over queries of |returned top-10 ∩ true top-10| / 10

So 0.95 means that on average 9.5 of the 10 true neighbors were found. Order does not matter:
it compares the two sets of IDs, not their ranking. The ground truth files store 100
neighbors per query, and only the first 10 are used.

**Why it is the main quality metric.** Approximate indexes return *some* close vectors
quickly, but may miss true neighbors (HNSW can stop its graph walk too early; a quantized
index can misjudge distances). Recall measures exactly that loss of accuracy, independent of
speed, so every method can be compared on the same scale. Speed (QPS) is only meaningful next
to a recall value: a method that is fast but returns wrong neighbors is not useful.

**Why Flat must give exactly 1.0.** Flat compares the query with every stored vector using
the exact distance, then keeps the 10 smallest. That is precisely how the ground truth is
defined, so Flat's answer *is* the ground truth. It therefore serves as a correctness check
for the whole pipeline: if Flat scores below 1.0, something is wrong (wrong metric, missing
normalization, IDs shifted, wrong ground truth file), not with the index.

Small caveats: with the shipped full-dataset ground truth, a value like 0.9999 can appear
when two neighbors are at exactly the same distance (a tie) and Flat picks the other one,
or from tiny floating-point differences. On the 100k subsets the ground truth is recomputed
with an exact search on the same data, so 1.000 is expected exactly. In the SIFT 100k test,
Flat gave recall 1.000.

**What I learned:** recall@10 is the fraction of true top-10 neighbors an index finds;
exact Flat search defines the ground truth, so 1.0 for Flat validates the measurement setup
before approximate methods are compared.


### Q: How does HNSW build its graph and search it? What do M, efConstruction and efSearch control?

**The idea.** HNSW (Hierarchical Navigable Small World) stores the vectors as nodes in a graph, where each node is linked to some of its near neighbours. To answer a query, it walks the graph and always moves towards nodes that are closer to the query. It does not compare the query with every vector, as Flat does. The graph has several layers:
- Layer 0 holds every vector.
- Each higher layer holds a random, exponentially smaller subset of the vectors.

The top layers are sparse and have long links, like motorways. The bottom layer is dense and has short links, like local streets.

**Building the graph.** Vectors are inserted one at a time:
1. The new vector gets a random top level (most vectors only get level 0).
2. Starting from the entry point at the top layer, a greedy search moves down layer by layer and finds the closest existing node at each level.
3. From the vector's own top level down to layer 0, a wider search keeps a candidate list of size **efConstruction**. From those candidates, up to **M** neighbours are chosen, using a heuristic that prefers neighbours in different directions. The new node is linked both ways to them. If an old node now has too many links, its list is pruned. In FAISS, layer 0 allows 2·M links.

**Searching.**
1. Greedy search with a list of size 1 runs through the upper layers to find a good entry point on layer 0.
2. On layer 0, a best-first search keeps a list of the **efSearch** closest candidates found so far. It keeps expanding their neighbours until no unvisited candidate is closer than the worst one in the list.
3. The top k = 10 of that list are returned.

**What each parameter controls**

| Parameter | Phase | Effect |
|---|---|---|
| M | build (fixed after) | Links per node. Higher M gives a better-connected graph and higher recall, but a bigger index (about M·2·4 bytes per vector for the links, on top of the raw floats), a slower build, and more distance computations per step. |
| efConstruction | build only | How hard the build searches for good neighbours. Higher values give a better graph and higher recall at the same efSearch, but a slower build. It does not change index size. |
| efSearch | query time (changeable without rebuilding) | Width of the search list. Higher values mean higher recall but lower QPS. This is the knob that draws the recall–QPS curve. It must be at least k. |

**In our benchmark.** We build HNSW for M ∈ {16, 32} and efConstruction ∈ {100, 200}. For each index we sweep efSearch from 16 to 512, so each build gives one recall–QPS curve.

On the SIFT 100k subset:
- Flat (exact search) gave recall 1.000 at about 2,250 QPS.
- HNSW with M=16 and efSearch=32 already reached recall 0.956 at about 15,200 QPS, roughly 7× faster for under 5% recall loss.
- Recall rose as efSearch grew, while QPS fell.
- M=32 reached higher recall at the same efSearch, but was slower per query and had a larger index. This is the memory and speed versus accuracy trade-off that M controls.

On random data, HNSW recall was much lower (0.22–0.97). Uniform random vectors have no cluster structure, so "closer neighbours lead towards the query" works poorly. That is why HNSW is evaluated on real datasets like SIFT, GloVe and Yahoo MiniLM.


### What do the SIFT 100k results show about the recall–speed trade-off of HNSW, and how do M and efConstruction shift it?

On a 100,000-vector subset of SIFT (1,000 queries, recall@10, one search thread), exact Flat search reached recall 1.000 at about 1,770 QPS. Every HNSW configuration traced a curve as efSearch grew from 16 to 512: recall rose, and QPS fell roughly in proportion to efSearch. HNSW reaches high recall long before it has to look at a large part of the data.

- **efSearch** is the main knob. For M=16, efConstruction=200: efSearch 16 gave recall 0.875 at 26,000 QPS, efSearch 32 gave 0.956 at 15,700 QPS, and efSearch 128 gave 0.998 at 4,900 QPS. Recall reached 1.000 at efSearch 256.
- **efConstruction 200 vs 100** gave about +0.01 recall at the same efSearch (0.946 → 0.956 for M=16 at efSearch 32), for a small drop in QPS. A better-built graph needs less search effort at query time.
- **M=32 vs M=16** gave higher recall at the same efSearch but lower QPS: each step checks more neighbours, and the index stores twice as many links.

The best configuration depends on the recall target, which is why methods are compared at equal recall and not at equal parameters:
- At recall ≥ 0.95, M=16 / efConstruction=200 / efSearch=32 wins: 15,700 QPS, about 9× Flat.
- At recall ≥ 0.99, M=32 / efConstruction=200 / efSearch=64 wins: recall 0.993 at 7,300 QPS, about 4× Flat.

Tail latency (p99) comes from only the slowest ~10 of the 1,000 queries, so single p99 values are noisy (for example 0.36 ms at efSearch 64 against 0.27 ms at efSearch 128). Trends should be read from QPS and recall.