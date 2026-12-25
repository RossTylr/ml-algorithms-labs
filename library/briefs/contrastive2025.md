# contrastive2025 — study brief

## Citation
Oko, K., Lin, L., Cai, Y. and Mei, S. (2025). A Statistical Theory of Contrastive Pre-training and Multimodal
Generative AI. arXiv:2501.04641.

## Central figure
Figure 6: test risk (solid) and excess risk over Bayes (dashed) against the flip probability p_flip (0.02–0.4), the
chance a node of the generating tree ignores its parent, for (a) CLIP training, (b) zero-shot classification, (c)
conditional diffusion, (d) vision-language models. Data: a simulated Joint Generative Hierarchical Model (shared root,
two trees of depth 4); transformer encoders. Claim: standard training leaves a CLIP excess risk,
yet downstream risks sit near Bayes; a guided loss imitating belief propagation drives
the excess risk to nearly zero.

## Result
Lemma 1 (from Oord et al. 2018): for every K ≥ 2 negatives, the InfoNCE (CLIP) risk over all scores S(x, y) is
minimised exactly by S* = log P(x, y)/(P(x)P(y)) + const, the pointwise mutual information (PMI); as K → ∞ the minimum
gives the mutual information. Corollary 1: encoders achieving it are sufficient statistics (Fisher–Neyman).
Proposition 1: with bounded scores (Assumption 1), the sufficiency gap Suff(S), a sum of two expected KL divergences
between true and S-induced conditionals, equals the K → ∞ excess risk and is at most the K-sample excess
risk times (1 + C/K). Downstream errors are bounded by Suff (data-processing inequality). The spectral view is cited,
not used: HaoChen et al. (2021) for spectral contrastive losses, Nakada et al. (2023) linking linear CLIP to an SVD.

## What synthetic data cannot test
- Whether two altered copies of a real scan share the lesion more than scanner, site or texture: the generator fixes
  what survives each alteration.
- Real image–report pairs: here the two "modalities" are two copies of one patch.
- Whether Assumption 1 (PMI bounded) holds for real data, where some pairs are near-impossible.
- Transformers imitating belief propagation on real hierarchies (Sections 4–5).

## Reproduce in spirit
1. A discrete toy with two shared factors (lesion, texture), each flipped between the two views with its own
   probability; known joint P.
2. Fit the in-batch InfoNCE with p-dimensional embeddings; compare the learned S with log PMI (Lemma 1).
3. Sweep the texture's flip probability at p below the PMI's rank: which factor the score keeps, and Suff (Prop. 1).
4. On patches: does the representation keep what the alterations leave shared?
