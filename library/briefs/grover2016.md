# grover2016 — study brief

## Citation
Grover, A. and Leskovec, J. (2016). node2vec: Scalable Feature Learning for Networks. *Proc. KDD '16*, 855–864.

## Central figure
Figure 3, not a grid, draws the Les Misérables network (77 nodes) twice, each node coloured by its k-means
cluster of node2vec vectors (d = 16); no axes, no score. Top, p = 1, q = 0.5: colours follow the sub-plots
(homophily). Bottom, p = 1, q = 2: colours follow structural roles ("bridges", periphery), judged by eye. Claim: p
and q steer the vectors between communities and roles. The grid: p, q ∈ {0.25, 0.5, 1, 2, 4}, chosen on 10% of
labels (§4.2); Figure 5a varies p and q one at a time.

## Result
After the step t → v, the next unit x is weighted 1/p if x = t, 1 if x is linked to t, 1/q otherwise (§3.2.2).
q > 1 keeps walks local (BFS-like, said to give structural equivalence); q < 1 sends them outwards (DFS-like, said to
give homophily). DeepWalk is p = q = 1, with negative sampling. Defaults: d = 128, r = 10 walks of
length l = 80 per node, window k = 10, one epoch. Macro-F1 gains over DeepWalk: 22.3%, 1.3%, 21.8% (Table 2). Link
prediction, half the edges held out: Hadamard AUC 0.9680, 0.7719, 0.9366 against Adamic–Adar's 0.8289, 0.7126,
0.8315 (Table 4). Scores rise with r and l (Figure 5a); time grows linearly with nodes (Figure 6). §4.4 swaps the
names p and q; §3.2.2's are used.

## What synthetic data cannot test
- Whether Figure 3's bottom clusters are roles: the paper scores no role labels; its reading is by eye.
- Its real multi-label tasks: a synthetic unit has one site and one specialty.
- Whether p and q chosen on one network carry to another: the generator draws one kind of network.

## Reproduce in spirit
1. The second-order step by hand on Figure 2's five nodes.
2. The 5 × 5 p, q grid on referral networks with two built truths, sites (communities) and ED/radiology hubs (a
   role); score vectors on both, hubs against degree alone.
3. Figure 3 in spirit: k-means of the vectors at p, q = 1, 0.5 and 1, 2, against sites and hubs.
4. Held-out links against Table 3's heuristics and the generator's own link chance.
