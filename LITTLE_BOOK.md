# The Little Book of Clinical ML

*One idea and one figure per page. Generated from 2 built notebooks; regenerated on every build.*

## 00 — Mathematical Foundations

### Vectors, Matrices & Operations

Think of a lab report as a set of coordinates. A patient with twelve test results is one point in a twelve-direction space, and the arrow from the "all results zero" point to that patient is their **vector**. A table of many patients, one row each, is a **matrix**. Two patients are alike if their arrows point the same way: the **dot product** multiplies their results test by test and adds the products up (big when both are high on the same tests), and the **cosine** divides out how long each arrow is, leaving only the angle, from 1 (same direction) through 0 (unrelated) to −1 (opposite). A section commander reading two patrol reports does the same thing: do both reports flag the same grid squares, regardless of how long each report is? Two warnings come with it. The answer changes if one test is written in different units, because that stretches one direction of the space. And a test that is a copy of another adds no new direction, which the **rank** (the number of genuinely independent tests) counts.

> 📈 *Multiplying one biomarker by ten or a hundred\nlowers the AUC of both measures*

<sub>P1 · predict · `00_mathematical_foundations/01_linear_algebra/01_vectors_matrices_operations.ipynb`</sub>

### SVD & Low-Rank Approximation

_(plain paragraph not yet written — teach-back pending)_

> 📈 *{len(te)} test patches — rank 1 ({H + W + 1} numbers): reader B {B_.bits[1]:.3f} bits; reader A first reaches 0.95 bits at rank {A_.index[A_.bits >= 0.95][0]}*

<sub>P1 · predict · `00_mathematical_foundations/01_linear_algebra/03_svd_low_rank_approximation.ipynb`</sub>
