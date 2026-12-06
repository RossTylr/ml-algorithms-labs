# cortes1995 — study brief

## Citation
Cortes, C. and Vapnik, V. (1995). Support-Vector Networks. *Machine Learning* 20, 273–297.

## Central figure
Figure 5: decision surfaces for several two-class pattern sets in the plane (raw coordinates, no axes drawn), all with the degree-2 polynomial kernel K(u, v) = (u·v + 1)² (eq. 39). Black and white bullets are the classes; support patterns are double-circled, training errors crossed. Claim: each surface is optimal (no degree-2 polynomial makes fewer training errors), and the support patterns are few relative to the training patterns.

## Result
The paper joins three ideas: the widest-margin hyperplane, whose weight vector combines support vectors only (eq. 14); the soft margin, admitting training errors at a price C (eq. 24, σ = 1 to avoid NP-completeness); and the "convolution of the dot-product" (eq. 34–37), now the kernel, which builds the hyperplane in a feature space without computing it. The expected test error is bounded by expected support vectors ÷ training patterns (eq. 5); no dimension enters the bound. On US Postal Service digits (7,300 training, 2,000 test, 16×16 pixels, not linearly separable), raw error fell from 12.0% at degree 1 (200 support vectors) to 4.2–4.7% at degrees 2–7 (127–190) while the feature space grew to about 10¹⁶ dimensions; the bound held with the observed counts. On NIST (60,000 / 10,000), one degree-4 machine reached 1.1% test error, beside LeNet4, with no built-in knowledge of image geometry.

## What synthetic data cannot test
- Whether real diagnoses fall on either side of a degree-2 surface: here the shapes are chosen, and two of them (rings, xor) have degree-2 true boundaries by construction.
- The benchmark claim against hand-built networks: no domain-specific rival exists for two unnamed markers.
- Whether few support vectors still mean good generalisation in very high dimension: two markers cannot stand in for 256 pixels.
- Label noise of unknown form: the generator redraws one diagnosis in a hundred uniformly at random, independent of the markers.

## Reproduce in spirit
1. Draw several two-class shapes in the plane and fit the soft-margin machine with linear, degree-2 polynomial and RBF kernels.
2. Ring the support vectors and cross the training errors, as Fig. 5 does.
3. Set each fit's support-vector share beside its error on later patients (eq. 5).
4. Sweep C to show the soft margin trading corridor width for patients inside it.
