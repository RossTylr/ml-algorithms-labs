# shannon1948 — study brief

## Citation
Shannon, C. E. (1948). A Mathematical Theory of Communication. *Bell System Technical Journal* 27, 379–423 and 623–656.

> Provenance note: this environment had no PDF renderer or text extractor, so the PDF named in `library/curated.yaml` could not be opened. This brief is written from the paper's well-known content (Section 6, Fig. 7) and must be checked by hand against the PDF before it is relied on.

## Central figure
Fig. 7 (Section 6, "Choice, Uncertainty and Entropy"). x-axis: p, the probability of one of two possible outcomes (the other has q = 1 − p). y-axis: H in bits, H = −(p log₂ p + q log₂ q). A symmetric hump: H = 0 at p = 0 or 1 (no uncertainty), maximum 1 bit at p = 0.5. Claim: uncertainty is a single measure that is largest when outcomes are equally likely, and any move of p away from 0.5 reduces it.

## Result
Entropy is the only measure of "how much choice" that is continuous in the probabilities, grows with the number of equally likely outcomes, and adds across decompositions. Conditioning cannot increase it: H(Y|T) ≤ H(Y). The gap, H(Y) − H(Y|T), is the information a signal carries about the quantity of interest. Sections 28–29 add that a source can be reproduced to a stated fidelity at a lower rate than exact reproduction needs, the seed of lossy compression.

## What synthetic data cannot test
- Shannon's theorems are mathematical, so there is nothing to confirm or refute empirically. Synthetic data only illustrates them.
- The generator fixes P(lesion) = 0.5, so the prior entropy is 1 bit by construction. In practice prevalence is far lower, the prior is far less uncertain, and a test buys fewer bits.
- Real imaging noise is neither white nor stationary. Shannon's fidelity criterion needs a distortion measure matched to the clinical task, and that choice cannot be validated here.
- The paper says nothing about SVD. The link is ours: truncating the spectrum is a lossy code.

## Reproduce in spirit
1. Plot H(p) for a binary variable (Fig. 7) and mark the lesion prior.
2. Turn a rank-k summary of each patch into a positive/negative test.
3. Compute the posterior entropy H(Y|T) and mark both posteriors on the curve.
4. Plot the information gained, H(Y) − H(Y|T), against rank k and against storage.
5. Never claim the paper's numbers, only its shape: the hump, and conditioning that never increases uncertainty.
