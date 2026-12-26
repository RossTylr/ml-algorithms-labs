# vaswani2017 — study brief

## Citation
Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł. and Polosukhin, I. (2017). Attention Is All You Need. NIPS 2017.

## Central figure
Figure 1: a diagram, no axes. Encoder (left): token embedding plus positional encoding, then N = 6 identical layers of multi-head self-attention and a position-wise feed-forward network, each wrapped as LayerNorm(x + Sublayer(x)). Decoder (right): the same with masked self-attention and a third sub-layer attending to the encoder. Claim: sequences can be modelled by attention alone, without recurrence or convolution. Figure 2 draws scaled dot-product and multi-head attention.

## Result
Attention(Q, K, V) = softmax(QKᵀ/√d_k)V. If the components of q and k are independent with mean 0 and variance 1, q·k has variance d_k (footnote 4); the authors "suspect" that large dot products push the softmax into regions of very small gradient, hence 1/√d_k. No run without the scaling is reported. Base model: d_model 512, d_ff 2048, h = 8, d_k = 64; 28.4 BLEU (a score for overlap with human translations) on WMT 2014 English–German with the big model. Table 3: one head 24.9 against 25.8 for eight; learned positions 25.7 against 25.8 for sinusoids. Sinusoids were chosen because they "may allow the model to extrapolate" to longer sequences, a hypothesis the paper does not test; so too that PE(pos + k) being linear in PE(pos) makes relative positions easy to learn. Section 4 says heads "clearly learn to perform different tasks", from inspecting examples.

## What synthetic data cannot test
- Translation quality, training cost, or any gain over recurrent or convolutional translators.
- What heads learn from real language: our notes are templates with two cue words.
- Behaviour at d_model 512, six layers and 4.5 million sentence pairs, or with dropout and label smoothing.
- The decoder, its mask and encoder–decoder attention.

## Reproduce in spirit
1. Encoder half of Figure 1, small: embeddings plus sinusoids, two post-norm layers, a class read at one word.
2. Footnote 4: variance of q·k against d_k; softmax gradient with and without √d_k; then train both ways.
3. Heatmap of one word's attention, checked against the word it should refer to, and by blocking it.
4. No positions, learned and sinusoidal; then notes longer than any trained on.
