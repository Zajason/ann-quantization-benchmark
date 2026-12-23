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

On a 100,000-vector subset of SIFT (recall@10 and QPS over 10,000 queries, latency over 1,000, one search thread), exact Flat search reached recall 1.000 at about 1,770 QPS. Every HNSW configuration traced a curve as efSearch grew from 16 to 512: recall rose, and QPS fell roughly in proportion to efSearch. HNSW reaches high recall long before it has to look at a large part of the data.

- **efSearch** is the main knob. For M=16, efConstruction=200: efSearch 16 gave recall 0.875 at 26,000 QPS, efSearch 32 gave 0.956 at 15,700 QPS, and efSearch 128 gave 0.998 at 4,900 QPS. Recall reached 1.000 at efSearch 256.
- **efConstruction 200 vs 100** gave about +0.01 recall at the same efSearch (0.946 → 0.956 for M=16 at efSearch 32), for a small drop in QPS. A better-built graph needs less search effort at query time.
- **M=32 vs M=16** gave higher recall at the same efSearch but lower QPS: each step checks more neighbours, and the index stores twice as many links.

The best configuration depends on the recall target, which is why methods are compared at equal recall and not at equal parameters:
- At recall ≥ 0.95, M=16 / efConstruction=200 / efSearch=32 wins: 15,700 QPS, about 9× Flat.
- At recall 0.99 (interpolated), M=16 and M=32 with efConstruction=200 are practically tied: about 8,300 and 8,000 QPS, roughly 4.5× Flat.

Tail latency (p99) comes from only the slowest ~10 of the 1,000 queries, so single p99 values are noisy (for example 0.36 ms at efSearch 64 against 0.27 ms at efSearch 128). Trends should be read from QPS and recall.


### Why is comparing methods at equal recall fairer than comparing them at the same parameter values?

**Parameters don't mean the same thing across methods.** HNSW is tuned with efSearch, IVF-PQ with nprobe, and quantized indexes with re-ranking use the number of candidates to re-rank. There is no "same value" of efSearch and nprobe. Flat has no search parameter at all.

**Even within one method, the same value means different work.** With efSearch=32, an M=32 graph checks more neighbours per step than an M=16 graph, so it does more work and finds more true neighbours.

**Speed and accuracy trade off.** Almost any approximate index can be made faster by letting it miss more neighbours. A QPS number therefore says little unless we also know the recall it was achieved at. Fixing the recall makes every method deliver the same answer quality, and then QPS, latency and memory can be compared directly.

**Example from our SIFT 100k results (efConstruction=200):**

| Comparison | M=16 | M=32 | What it suggests |
|---|---|---|---|
| Same parameter (efSearch=32) | recall 0.956, 15,658 QPS | recall 0.970, 12,778 QPS | M=16 looks about 23% faster, but it is also less accurate |
| Equal recall (0.95, interpolated) | about 16,400 QPS | about 15,400 QPS | M=16 is only about 7% faster |

Most of the apparent advantage came from M=16 returning less accurate results.

**How we do it.** For each configuration we sweep the search parameter, keep the best recall–QPS points, and interpolate the QPS at recall 0.90 and 0.95. If a configuration never reaches the target, its cell stays blank. This also shows a real limit: a heavily compressed index may never reach 0.95 without re-ranking.

**Limits.** The result depends on the chosen target, so we report more than one. Equal recall also doesn't cover memory or build time, so those are reported next to it.


### What is a Pareto frontier, and how can I find the QPS at exactly recall 0.90 and 0.95?

**Pareto frontier.** Each run gives a point (recall, QPS), and we want both to be high. A point is *dominated* if another point is at least as good in both and better in one. The Pareto frontier is the set of points that are not dominated: the best trade-offs available, where gaining recall always costs speed.

**Examples from our SIFT 100k results:**
- *Dominated:* M=32, efConstruction=100, efSearch=64 gave recall 0.988 at 8,163 QPS. M=16, efConstruction=200, efSearch=64 gave 0.989 at 8,684 QPS, which is better in both, so there is no reason to choose the first.
- *Not dominated:* for M=16, efConstruction=200, efSearch=16 (0.875 at 26,043 QPS) and efSearch=32 (0.956 at 15,658 QPS) are both on the frontier. One is faster, the other more accurate.

**Why we need interpolation.** The sweep only tests a few efSearch values, so no run lands on exactly 0.90 or 0.95. We estimate the QPS there from the two frontier points on either side.

**Method, for each configuration:**
1. Keep only the frontier points and sort them by recall.
2. Find the neighbours of the target recall r: (r1, q1) just below and (r2, q2) just above.
3. Draw a straight line between them: `QPS(r) = q1 + (r - r1) / (r2 - r1) * (q2 - q1)`
4. If no point reaches r, leave the cell blank. Extrapolating would invent a result.

**Worked example (M=16, efConstruction=200).** Both targets lie between efSearch=16 (0.875, 26,043) and efSearch=32 (0.956, 15,658):
- Recall 0.90: the fraction is (0.90 - 0.875) / 0.081 = 0.31, so QPS ≈ 26,043 - 0.31 × 10,385 ≈ 22,800
- Recall 0.95: the fraction is (0.95 - 0.875) / 0.081 = 0.93, so QPS ≈ 26,043 - 0.93 × 10,385 ≈ 16,400

**Limits.** These are estimates, because the real curve is not a straight line between two points. The closer together the measured points are, the better the estimate. A finer sweep around the target (for example efSearch 20, 24, 28) would reduce the error.


### Why does the recall vs QPS plot use a log scale on the y-axis?

**What a log scale does.** On a linear axis, equal distances mean equal *differences* (+1,000 QPS). On a log axis, equal distances mean equal *ratios* (2× faster is the same height anywhere on the plot).

**Reason 1: QPS covers a very wide range.** In our SIFT 100k results it goes from about 1,300 QPS (M=32, efSearch=512) to about 27,700 QPS (M=16, efSearch=16), a factor of roughly 22. On a linear axis the fast, low-recall points would fill the plot. The slow points would be squeezed against the bottom: 1,508 and 2,889 QPS would be only about 5% of the axis height apart, although one is almost twice as fast as the other. Those slow points matter most, because they are the high-recall ones.

The range should grow on the full datasets. Flat compares each query with every vector, so with 10× more vectors it does 10× more work, while the work HNSW does grows much more slowly.

**Reason 2: speed is naturally compared as a ratio.** We say "9× faster than Flat", not "14,000 QPS faster". On a log axis, the vertical gap between two curves at the same recall is the speed-up. The same gap means the same speed-up everywhere on the plot.

**Reason 3: the parameter sweep is multiplicative.** efSearch doubles at each step (16, 32, 64, ...), and each doubling cuts QPS by a similar factor. For M=16, efConstruction=100, going from efSearch 64 to 512 gives 9,541 → 5,256 → 2,889 → 1,508 QPS, about 1.8-1.9× slower each time. On a log axis these steps are nearly evenly spaced.

**Why recall stays linear.** Recall only goes from 0 to 1, so it doesn't span several orders of magnitude.

**What to watch for.** A log axis makes big differences look small: a modest vertical gap can be a 2× speed-up. The axis should be clearly labelled as logarithmic, and exact values should be read from the equal-recall table.


### Looking at my SIFT1M results, why does a larger M give higher recall but a bigger index and slower build?

M is the number of neighbours each vector is linked to in the HNSW graph (FAISS allows up to 2·M links on the bottom layer).

**Results on SIFT1M (1 million vectors, recall and QPS over 10,000 queries, one search thread):**

| | M=16 | M=32 |
|---|---|---|
| Recall at efSearch=64 (efConstruction=200) | 0.968 | 0.981 |
| QPS at efSearch=64 (efConstruction=200) | 5,573 | 4,454 |
| Index size per vector | 656 bytes | 784 bytes |
| Build time, efConstruction=100 | 75 s | 84 s |
| Build time, efConstruction=200 | 184 s | 156 s |

**Higher recall.** With more links there are more paths to each vector, so the search is less likely to stop in an area where every linked neighbour is farther from the query while a true neighbour sits elsewhere. Each visited node also reveals more candidates. The cost is more distance computations per step, which is why QPS drops at the same efSearch.

**Bigger index.** Both graphs store the full vector: 128 dimensions × 4 bytes = 512 bytes. The rest is links, at 4 bytes each:
- M=16: 2 × 16 × 4 = 128 bytes on the bottom layer
- M=32: 2 × 32 × 4 = 256 bytes on the bottom layer

The remaining ~16 bytes are the upper layers and bookkeeping. Doubling M therefore adds 128 bytes per vector, exactly the difference measured (784 - 656), and makes the index about 20% bigger.

**Slower build (in theory).** Each inserted vector has to compare more neighbours while searching for its place, choose more links, and update more existing nodes. With efConstruction=100, M=32 did take longer (84 s against 75 s). With efConstruction=200 it was *faster* (156 s against 184 s), which goes against the theory. Each index was built only once, on a laptop using all cores, so other running programs or heat can change the time. Build times need repeated runs on a quiet machine before drawing a conclusion.

**Is a larger M worth it?** Not here. At equal recall 0.95, M=16 and M=32 (efConstruction=200) reach 6,807 and 6,901 QPS, practically the same, while M=32 uses 20% more memory. A larger M is usually more useful for higher recall targets or higher-dimensional data.


### Why can HNSW be hundreds of times faster than Flat with only a small recall loss?

**It compares the query with far fewer vectors.** Flat computes the distance to all 1,000,000 SIFT vectors for every query. HNSW starts from an entry point, uses the sparse upper layers to jump close to the right region, and then explores only a small neighbourhood on the bottom layer. With M=16 and efSearch=64 it expands on the order of 64 nodes with up to 32 links each, so at most about 2,000 distances: roughly 0.2% of the data.

**The recall loss is small because the graph leads to the right region.** Each vector is linked to vectors near it, so a query's true neighbours are usually linked to each other or a few hops apart. Once the search finds one, it tends to find the rest. The shortlist of efSearch candidates also lets it follow several paths at once, so one bad step rarely ruins the result.

**Results on SIFT1M (M=16, efConstruction=200, one thread; Flat: 223 QPS):**

| efSearch | Recall@10 | QPS | Speed-up over Flat |
|---|---|---|---|
| 16 | 0.808 | 15,553 | 70× |
| 32 | 0.911 | 9,570 | 43× |
| 64 | 0.968 | 5,573 | 25× |
| 128 | 0.990 | 3,074 | 14× |
| 512 | 0.999 | 707 | 3× |

**Why we see 25× and not 500×.** HNSW does roughly 500× fewer distance computations at efSearch=64, but each one is more expensive. It jumps to random places in memory, which causes cache misses, and it also has to maintain the shortlist and the list of visited nodes. Flat reads memory in order and uses highly optimized vector instructions.

**The advantage grows with the dataset.** From 100k to 1M vectors, Flat became about 8× slower (1,767 → 223 QPS), because its work grows in proportion to the number of vectors. HNSW at efSearch=64 became only about 1.6× slower (8,684 → 5,573 QPS), because its work grows roughly logarithmically. Speed-ups in the hundreds are therefore realistic on much larger datasets, but not at high recall on this one.

**What it costs.** HNSW needs more memory (656 against 512 bytes per vector) and minutes of build time instead of under a second. The last bit of recall is expensive: going from 0.990 to 0.999 cuts QPS by more than 4×.