# goodfellow2014 — study brief

## Citation
Goodfellow, I. J., Pouget-Abadie, J., Mirza, M., Xu, B., Warde-Farley, D., Ozair, S., Courville, A. and Bengio, Y. (2014). Generative Adversarial Nets. arXiv:1406.2661v1.

## Central figure
Figure 1: four panels, a drawing, not a result. Across: one number x. Dotted black: density of the data. Solid green: density of the generator's samples. Dashed blue: the discriminator D(x). Below, arrows from uniform z to x = G(z). (a) A pair near convergence, D partly accurate. (b) D trained alone reaches D*(x) = p_data/(p_data + p_g). (c) After an update to G, samples have moved to where D says "data". (d) After several steps, given enough capacity, p_g = p_data and D = 1/2 everywhere. Claim: alternating play reaches the data distribution.

## Result
Eq. 1: min over G, max over D of E log D(x) + E log(1 − D(G(z))). Proposition 1 gives D*. Theorem 1: with D*, the criterion is −log 4 + 2·JSD(p_data‖p_g), least (−log 4) only at p_g = p_data. Proposition 2: convergence if both have enough capacity, D reaches its optimum at each step and p_g itself is updated; the authors say networks lack this guarantee. Algorithm 1 alternates k judge steps (k = 1 in their experiments) with one generator step, using momentum. In practice G maximises log D(G(z)), as log(1 − D) saturates early. Parzen-window log-likelihood: MNIST 225 ± 2, Toronto faces 2057 ± 26; the authors call this measure high-variance and poor in high dimensions. Section 6 warns of "the Helvetica scenario": G trained too much without updating D maps many z to the same x.

## What synthetic data cannot test
- That samples are "at least competitive with the better generative models" on digits, faces and natural images.
- That samples are not memorised from real training pictures (their nearest-neighbour columns).
- That a generator gains statistically from never seeing the data directly.

## Reproduce in spirit
1. Use one number per lesion patch: how far its brightest spot stands out.
2. Train a small maker and judge; draw real and made densities, the judge and D*, with arrows from z.
3. Freeze the maker and train the judge (b); then move only the maker (c); then play on (d).
4. Follow the game for thousands of rounds; give the maker extra steps to seek the Helvetica scenario.
