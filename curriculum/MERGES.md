# Manifest merges and cuts — 30 Nov 26 (D6)

One notebook per method, at most three experiments, five figures. 266 notebooks → 183 across the same 145 topics.

Rules applied, in this order:

1. Where a topic held variants of one method (intuition / from scratch / library; the same method on two datasets; one family split by sub-variant), they became one entry under the first id. Topics of four (SVM, k-means, transformer architectures) were merged by the same rule.
2. The merged entry keeps the first entry's band, goal, gds, dataset and subject. Its title names the method. `study:` is the first entry's; where it had none, a merged entry's `study:` is carried only if the library gives it a `reproduce:` figure. Every other `study:` and `refs:` key is carried into `refs:`.
3. Experiments: the three that best answer the band's question, chosen from every merged entry's list. Any error-analysis experiment is kept; where a `study:` has a matching experiment, it is kept. Entries already at three or fewer are unchanged — none were padded.
4. `visuals:` is min(existing, 5).

Ids are stable: a merged entry keeps its first id, and the ids merged into it are retired, so some topics now have gaps (08.03, 15.03, 21.02).

## Merges (59)

old ids → new id "title" — experiments dropped

- 00.02.01 + 00.02.02 → 00.02.01 "Derivatives, Chain Rule, Jacobians & Hessians" — dropped: hand vs code gradients on a 3-stage pathway; Newton vs GD on a 2-parameter outcome; vanishing/exploding over long pathways
- 01.01.01 + 01.01.02 → 01.01.01 "Python Patterns for Health Data" — dropped: pipeline from classes; lru_cache; itertools.product grid
- 01.02.01 + 01.02.02 → 01.02.01 "NumPy — Arrays, Broadcasting, Linear Algebra & einsum" — dropped: solve by hand vs np; occupancy at 100..100k draws; einsum batch ops
- 01.03.01 + 01.03.02 → 01.03.01 "pandas — DataFrames, GroupBy, Merge & Reshape" — dropped: category memory; method chain; pivot for reporting
- 02.02.01 + 02.02.02 + 02.02.03 → 02.02.01 "Hypothesis Testing — Parametric, Non-Parametric & Exact" — dropped: real effect → p near 0; t-test normal vs skewed; ANOVA → Tukey; Wilcoxon vs t; Kruskal-Wallis → Dunn; Fisher vs Chi²
- 02.03.01 + 02.03.02 → 02.03.01 "Discrete & Continuous Distributions" — dropped: empirical vs PMF; Normal → Log-normal; t at df 3/10/30/∞
- 03.02.01 + 03.02.02 → 03.02.01 "Feature Engineering — Transforms & Interactions" — dropped: linear vs sin/cos hour; lag 1/6/24h value; rolling 6h trend
- 04.01.01 + 04.01.02 → 04.01.01 "Simple Linear Regression — OLS & Diagnostics" — dropped: noise → R² decay; normal equation vs GD; clean diagnostics
- 04.02.01 + 04.02.02 → 04.02.01 "Multiple Linear Regression & Multicollinearity" — dropped: standardised vs raw; added-variable plots; drop one / PCA
- 04.04.01 + 04.04.02 + 04.04.03 → 04.04.01 "Ridge, Lasso & Elastic Net" — dropped: paths vs α; high-d vs OLS; validation curve; paths to zero; constraint regions; mixing sweep — study hastie2018 carried from a merged entry
- 04.09.01 + 04.09.02 → 04.09.01 "Gaussian Process Regression — Kernels & Posterior" — dropped: prior samples per kernel; lengthscale effects; marginal likelihood
- 05.01.01 + 05.01.02 → 05.01.01 "Logistic Regression — Sigmoid, Boundary & Regularisation" — dropped: noise; perfect separation blow-up; OvR vs softmax; per-class ROC
- 05.02.01 + 05.02.02 → 05.02.01 "k-Nearest Neighbours — Distance, k & Scale" — dropped: 0→50 noise biomarkers collapse; brute vs KD-tree; high-d failure; approximate NN
- 05.03.01 + 05.03.02 → 05.03.01 "Naive Bayes — Gaussian, Multinomial, Bernoulli & Complement" — dropped: violate independence; wrong variant on wrong type; vs class weights
- 05.04.01 + 05.04.02 + 05.04.03 → 05.04.01 "Decision Trees — Splitting, Pruning & Gain Ratio" — dropped: unlimited depth memorises; Gini vs entropy; categoricals without encoding; min_samples_leaf; gain vs gain ratio; missing strategies
- 05.05.01 + 05.05.02 + 05.05.03 + 05.05.04 → 05.05.01 "Support Vector Machines — Margin, Dual & Kernels" — dropped: outliers vs C; vs logistic; remove non-SVs; SV count vs C; γ 0.001→100; poly-2 on rings; heatmap; over/underfit; OvO vs OvR
- 05.07.01 + 05.07.02 → 05.07.01 "Online Linear Classifiers — Perceptron, SGD & Passive-Aggressive" — dropped: XOR; learning rate; loss comparison; partial_fit
- 06.02.01 + 06.02.02 → 06.02.01 "Random Forest — Feature Subsampling, OOB & Tuning" — dropped: noise features ignored; n_estimators plateau; depth×features heatmap; PDP/ICE
- 06.05.01 + 06.05.02 → 06.05.01 "Gradient Boosting — Function-Space Descent & Early Stopping" — dropped: residual animation; losses; too many trees; subsample
- 06.06.01 + 06.06.02 → 06.06.01 "XGBoost — Regularised Boosting & Constraints" — dropped: importance types; λ/α; custom loss; missing
- 06.07.01 + 06.07.02 → 06.07.01 "LightGBM & CatBoost" — dropped: leaf vs level; categoricals; vs manual target enc
- 06.09.01 + 06.09.02 → 06.09.01 "Stacking, Blending & Voting" — dropped: diversity; data efficiency; calibration; weights
- 07.01.01 + 07.01.02 + 07.01.03 + 07.01.04 → 07.01.01 "K-Means Family — Lloyd, k Selection & Variants" — dropped: 100 inits → WCSS histogram; disagreement; known-k; batch; medoid vs centroid; mixed γ; membership heatmap; m sweep
- 07.02.01 + 07.02.02 → 07.02.01 "Hierarchical Clustering — Linkage, Cutting & BIRCH" — dropped: chaining; DIANA; CF-tree
- 07.03.01 + 07.03.02 + 07.03.03 → 07.03.01 "Density-Based Clustering — DBSCAN, OPTICS, HDBSCAN & Mean Shift" — dropped: variable density fails; condensed tree; min_cluster_size; bandwidth; mode-seeking
- 07.04.01 + 07.04.02 → 07.04.01 "Gaussian Mixtures — EM & Model Selection" — dropped: EM animation; DP pruning
- 08.01.01 + 08.01.02 + 08.01.03 → 08.01.01 "Principal Component Analysis — Variance, Reconstruction & Variants" — dropped: centering; rank sweep; denoise; vs SVD; batch convergence; RBF unroll
- 08.03.01 + 08.03.02 → 08.03.01 "t-SNE & UMAP" — dropped: seed; n_neighbors/min_dist; supervised
- 08.05.01 + 08.05.02 → 08.05.01 "Feature Selection — Filter, Wrapper & Embedded" — dropped: Chi² on codes; vs Lasso
- 09.01.01 + 09.01.02 → 09.01.01 "Apriori — Support, Confidence, Lift & Itemsets" — dropped: pruning per level
- 10.03.01 + 10.03.02 → 10.03.01 "Fast Statistical Outlier Scores — Z-Score, IQR, Grubbs, HBOS, COPOD & ECOD" — dropped: copula tail; fences
- 11.01.01 + 11.01.02 → 11.01.01 "Kernel Density Estimation — Bandwidth, Kernels & Multivariate" — dropped: kernel; bin rules
- 12.01.01 + 12.01.02 + 12.01.03 → 12.01.01 "Topic Models — LSA, LDA & NMF" — dropped: word clouds; coherence; dynamic topics
- 12.02.01 + 12.02.02 → 12.02.01 "Word Embeddings — Word2Vec, GloVe & FastText" — dropped: t-SNE; co-occurrence
- 15.01.01 + 15.01.02 + 15.01.03 → 15.01.01 "Perceptron to MLP — Hidden Layers & Universal Approximation" — dropped: evolution; XOR; vs logistic; width vs depth; activations — study rumelhart1986 carried from a merged entry
- 15.03.01 + 15.03.02 → 15.03.01 "Optimisers & Learning-Rate Schedules" — dropped: ill-conditioned
- 16.01.01 + 16.01.02 → 16.01.01 "Convolution, Pooling & a First CNN" — dropped: stride/padding; params vs dense; curve — study rajpurkar2017 carried from a merged entry
- 16.02.01 + 16.02.02 + 16.02.03 → 16.02.01 "Classic CNN Architectures — LeNet to EfficientNet" — dropped: ReLU vs sigmoid; gradient flow; depthwise savings; scaling
- 17.01.01 + 17.01.02 + 17.01.03 → 17.01.01 "Recurrent Networks — RNN, LSTM, GRU & Bidirectional" — dropped: generated text; params vs accuracy; teacher forcing — study rajkomar2018 carried from a merged entry
- 18.01.01 + 18.01.02 → 18.01.01 "Self-Attention — Query, Key, Value, Heads & Positions" — dropped: per-head
- 18.02.01 + 18.02.02 + 18.02.03 + 18.02.04 → 18.02.01 "Transformer Architectures — Encoder, Decoder & Encoder–Decoder" — dropped: curve; attention evolution; generation; prefixes; patch embedding — study kaplan2020 carried from a merged entry
- 19.01.01 + 19.01.02 + 19.01.03 → 19.01.01 "Autoencoders — AE, VAE, β-VAE & VQ-VAE" — dropped: sparse; grid; interpolation; traversal; codebook
- 19.02.01 + 19.02.02 + 19.02.03 → 19.02.01 "Generative Adversarial Networks — GAN to CycleGAN" — dropped: conditioning; style; cycle consistency
- 19.03.01 + 19.03.02 + 19.03.03 → 19.03.01 "Diffusion & Flow Matching — DDPM, DDIM & Score-Based" — dropped: reverse animation; guidance; velocity — study song2021 carried from a merged entry
- 20.01.01 + 20.01.02 + 20.01.03 → 20.01.01 "Message-Passing GNNs — GCN, GraphSAGE, GAT & GIN" — dropped: rounds; sampling
- 21.02.02 + 21.02.03 + 21.02.04 → 21.02.02 "Temporal-Difference Learning — Monte Carlo, TD, SARSA, Q-Learning & TD(λ)" — dropped: episode traces; Q-table
- 21.03.01 + 21.03.02 → 21.03.01 "Deep Q-Networks — DQN, Double, Dueling, PER & Rainbow" — dropped: cumulative
- 21.04.01 + 21.04.02 + 21.04.03 → 21.04.01 "Policy-Gradient Methods — REINFORCE to SAC" — dropped: policy distribution; continuous control; trust region; twin critics
- 21.05.01 + 21.05.02 → 21.05.01 "Model-Based RL — Dyna-Q, World Models, MuZero & Dreamer" — dropped: none
- 22.02.01 + 22.02.02 + 22.02.03 → 22.02.01 "ARIMA Family — ACF/PACF, SARIMAX & VAR" — dropped: differencing; diagnostics; impulse response
- 22.04.01 + 22.04.02 + 22.04.03 → 22.04.01 "Deep Forecasting — DeepAR, N-BEATS, TFT, PatchTST & Foundation Models" — dropped: stacks; variable importance
- 23.01.01 + 23.01.02 + 23.01.03 → 23.01.01 "Bayesian Inference — Conjugacy, MCMC, HMC & Variational Inference" — dropped: autocorrelation; conditional; energy
- 24.01.01 + 24.01.02 → 24.01.01 "Bayesian Networks, MRFs & Belief Propagation" — dropped: none
- 24.03.01 + 24.03.02 → 24.03.01 "Bayesian Filtering — Kalman, EKF, UKF & Particle Filters" — dropped: none
- 26.01.01 + 26.01.02 → 26.01.01 "Hyperparameter Optimisation — Grid, Random, Bayesian & Hyperband" — dropped: none
- 28.01.01 + 28.01.02 → 28.01.01 "Survival Analysis — Kaplan-Meier, Cox, RSF & DeepSurv" — dropped: importance; neural hazard
- 28.04.01 + 28.04.02 → 28.04.01 "Recommender Systems — Collaborative Filtering to Two-Tower" — dropped: ANN
- 29.01.01 + 29.01.02 → 29.01.01 "Diagnostic Accuracy — Sensitivity, Specificity, PPV, NPV, ROC, MCC & κ" — dropped: ROC vs PR; MCC
- 29.04.01 + 29.04.02 → 29.04.01 "Cross-Validation, Nested CV & Model Comparison" — dropped: none

## Cuts on unmerged entries (13)

- 00.05.01 → 00.05.01 — dropped: information gain ↔ Gini
- 02.07.01 → 02.07.01 — dropped: fails on the max
- 05.06.01 → 05.06.01 — dropped: when QDA wins
- 05.09.01 → 05.09.01 — dropped: kernel
- 06.01.01 → 06.01.01 — dropped: bagging a linear model
- 06.03.01 → 06.03.01 — dropped: time
- 06.04.01 → 06.04.01 — dropped: overfit
- 06.08.01 → 06.08.01 — dropped: 
- 15.02.01 → 15.02.01 — dropped: ReLU fix
- 16.03.02 → 16.03.02 — dropped: pyramid
- 23.03.03 → 23.03.03 — dropped: neighbourhood structure sensitivity (queen vs rook)
- 28.03.01 → 28.03.01 — dropped: gravity vs threshold catchments
- 29.06.01 → 29.06.01 — dropped: builder difficulty vs reader difficulty (quiz scores)

## Topics left with more than one notebook (27) — different methods, not variants

These are why the count is 183, not about 150. Each holds methods with different objectives or algorithms; merging them would put two methods in one notebook.

- 00.01 Linear Algebra — vectors · eigendecomposition · SVD (and 00.01.01–03 are not to be edited)
- 00.03 Probability — Bayes · distributions · MLE/MAP
- 00.04 Optimisation — unconstrained gradient descent · constrained (Lagrange, duality)
- 07.05 Graph-Based — spectral clustering · affinity propagation
- 07.06 Other Methods — self-organising maps · CURE/CLARANS
- 08.02 Other Linear Methods — truncated SVD/FA/ICA · NMF and supervised LDA
- 08.03 Manifold Learning — t-SNE & UMAP (merged) · Isomap/LLE/MDS · random projections
- 09.03 Metrics & Sequential Patterns — rule-ranking metrics · sequential pattern mining
- 10.02 Density & Boundary Methods — LOF · one-class SVM/elliptic envelope
- 10.04 Learned & Ensemble — autoencoder reconstruction error · SUOD comparison
- 14.03 Deep Semi-Supervised — TSVM/MixMatch/FixMatch · contrastive self-supervision
- 15.03 Training Dynamics — optimisers & schedules (merged) · regularisation · initialisation · loss functions
- 16.03 Beyond Classification — segmentation · detection · ConvNeXt
- 17.03 Convolutional & Continuous — TCN/WaveNet · neural ODEs
- 18.03 Variants & Efficiency — Swin/DeiT/CLIP · mixture of experts · efficient attention · state space models
- 19.04 Energy & Flows — normalising flows · RBM/DBN
- 21.02 Tabular Methods — dynamic programming (model known) · TD family (merged; model unknown)
- 21.06 Advanced — hierarchical/inverse/multi-agent · offline RL · RLHF/DPO
- 23.02 Bayesian Models — BNN · GP · Bayesian optimisation
- 23.03 Probabilistic Programming — PPLs · nonparametrics · disease mapping
- 24.02 Sequential Models — HMM · CRF
- 27.01 Global Methods — permutation/drop-column importance · PDP/ICE
- 27.02 Local Methods — SHAP · LIME/anchors/counterfactuals
- 27.03 Deep Model Explanations — attribution maps · mechanistic interpretability
- 28.02 Causal Inference — propensity/IV · diff-in-diff/double ML
- 28.05 LLM Techniques — LoRA/quantisation · RAG/agents
- 29.05 Calibration & Bias-Variance — calibration · bias–variance decomposition

## Entries with fewer than three experiments (54)

Left as the manifest had them; a notebook with two experiments has two experiment blocks.

07.05.02, 07.06.02, 08.02.02, 08.03.04, 09.03.01, 09.03.02, 10.02.01, 10.04.02, 11.02.01, 13.01.01, 14.02.01, 14.03.01, 14.03.02, 15.03.03, 15.03.04, 16.03.03, 17.02.01, 17.03.01, 17.03.02, 18.03.01, 18.03.02, 18.03.03, 18.03.04, 19.04.01, 19.04.02, 19.05.01, 20.02.01, 21.01.01, 21.02.01, 21.06.02, 21.06.03, 22.01.01, 22.03.01, 23.02.01, 23.02.02, 23.02.03, 23.03.01, 23.03.02, 24.02.01, 24.02.02, 25.02.01, 27.01.01, 27.01.02, 27.02.01, 27.03.01, 27.03.02, 28.02.01, 28.05.01, 28.05.02, 29.02.01, 29.03.01, 29.05.01, 29.05.02, 29.07.01
