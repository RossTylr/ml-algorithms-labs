# kaplan2020 — study brief

## Citation
Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J. and Amodei, D. (2020). Scaling Laws for Neural Language Models. arXiv:2001.08361.

## Central figure
Figure 1: three log-log panels of test loss (cross-entropy per token, nats) against training compute, dataset size in tokens, and parameters without embeddings. Each is close to a straight line. Claim: loss falls as a power law in each factor "when not bottlenecked by the other two". Figures 4 and 9 show the bottleneck: with data fixed, loss stops improving as models grow, and the reverse.

## Result
L(N) = (N_c/N)^0.076 (models near convergence, data ample) and L(D) = (D_c/D)^0.095 (large model, early stopping). Together (eq. 1.5): L(N, D) = [(N_c/N)^(α_N/α_D) + D_c/D]^α_D. Doubling N multiplies loss by 0.95. N excludes embeddings: with them, the trend depends on depth (Figure 6). At fixed N, shape (depth, width, heads) matters little, except below two layers or at extreme depth-to-width ratios. Mostly decoder-only transformers, 768 to 1.5 billion parameters, 22 million to 23 billion WebText2 tokens, context 1024, Adam for 2.5 × 10⁵ steps, 10% dropout in the data-size runs. The fits subtract no floor. The authors say the trends "must eventually level off", because language has non-zero entropy; they saw no sign of it, and suggest (section 6.3) that distance from a noise floor would be a more meaningful measure where one is known. N_c and D_c depend on vocabulary and tokenisation and "do not have a fundamental meaning".

## What synthetic data cannot test
- The exponents 0.076 and 0.095, or that a straight line holds over orders of magnitude of real language.
- That loss is far above the entropy of text: a template generator's entropy is known and small models reach it.
- The compute law, critical batch size, and advice to train large models and stop early.
- Transfer to other text (their Figure 8), and shape independence.

## Reproduce in spirit
1. Tiny decoders of five widths, five numbers of notes, early stopping on held-back notes.
2. Compute the exact entropy per word from the generator.
3. Loss against N and D on log axes, raw and above that floor.
4. Fit without the largest model and foretell it; repeat with more steps, since "near convergence" is a condition.
