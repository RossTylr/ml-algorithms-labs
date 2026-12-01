# The Little Book of Clinical ML

*One idea and one figure per page. Generated from 6 built notebooks; regenerated on every build.*

## 00 — Mathematical Foundations

### Vectors, Matrices & Operations

Think of a lab report as a set of coordinates. A patient with twelve test results is one point in a twelve-direction space, and the arrow from the "all results zero" point to that patient is their **vector**. A table of many patients, one row each, is a **matrix**. Two patients are alike if their arrows point the same way: the **dot product** multiplies their results test by test and adds the products up (big when both are high on the same tests), and the **cosine** divides out how long each arrow is, leaving only the angle, from 1 (same direction) through 0 (unrelated) to −1 (opposite). A section commander reading two patrol reports does the same thing: do both reports flag the same grid squares, regardless of how long each report is? Two warnings come with it. The answer changes if one test is written in different units, because that stretches one direction of the space. And a test that is a copy of another adds no new direction, which the **rank** (the number of genuinely independent tests) counts.

> 📈 *Multiplying one biomarker by ten or a hundred\nlowers the AUC of both measures*

<sub>P1 · predict · `00_mathematical_foundations/01_linear_algebra/01_vectors_matrices_operations.ipynb`</sub>

### SVD & Low-Rank Approximation

_(plain paragraph not yet written — teach-back pending)_

> 📈 *{len(te)} test patches — rank 1 ({H + W + 1} numbers): reader B {B_.bits[1]:.3f} bits; reader A first reaches 0.95 bits at rank {A_.index[A_.bits >= 0.95][0]}*

<sub>P1 · predict · `00_mathematical_foundations/01_linear_algebra/03_svd_low_rank_approximation.ipynb`</sub>

### Derivatives, Chain Rule, Jacobians & Hessians

Picture walking a hill path in thick fog, with only your feet to tell you about the ground. The *derivative*, or *slope*, is how steeply the ground rises under your feet. On a dose–response curve (response plotted against dose) it is how much a patient's response changes for each extra unit of dose, at the dose they are on now: a positive slope says more drug gives more response, a negative slope says less drug does. The *second derivative*, or *curvature*, says whether the path is getting steeper or flatter as you walk; near a hilltop it flattens and then tips downhill. The *chain rule* handles rates that pass through a middle step, as in a drug calculation: if the response rises by a set amount per unit of blood level, and each tablet raises the blood level by a set amount, each tablet raises the response by the two amounts multiplied together. When several inputs move several outputs at once, the table of all those rates is the *Jacobian*. The table of how each slope changes as each input changes is the *Hessian*. A hilltop curves down in every direction, a bowl curves up in every direction, and a *saddle*, like a mountain pass, curves up one way and down the other. Two warnings come with all of this. The slope describes only the ground just under your feet, so one long stride can carry you over the top and down the far side. And a slope worked out from two readings with random scatter, taken close together, is mostly scatter.

> 📈 *(central figure)*

<sub>P2 · decide · `00_mathematical_foundations/02_calculus/01_derivatives_chain_rule_jacobians_hessians.ipynb`</sub>

### Probability Fundamentals & Bayes

Think of a smoke alarm in a large block of flats where real fires are rare. It rings for most real fires, but now and then it also rings for burnt toast. Toast burns far more often than flats catch fire, so most rings are toast. A screening test works the same way. Four terms carry the sums. *Prevalence* is the share of the people screened who have the disease. *Sensitivity* is the share of people with the disease whom the test calls positive. *Specificity* is the share of people without the disease whom the test calls negative. The *positive predictive value* (PPV) is what a patient with a positive result wants to know: of everyone who tests positive, the share who really have the disease. *Bayes' rule* is the sum that turns the first three into the fourth. The same sum can be done with counts of people, which the psychologist Gerd Gigerenzer calls *natural frequencies*. This notebook's patients are not real. A *generator*, a computer program, makes them up by fixed rules, so the truth about every patient is known. In one simulated clinic of 10,000 made-up patients at prevalence 0.01, 86 had the disease and the test caught 68 of them; it also flagged 2,161 of the 9,914 who were well. So 68 of the 2,229 positives were ill, 1 in 33, although the generator's rules make the test right for 0.788 of the ill and 0.788 of the well. The chance of disease before a test is the *prior*; the chance after it is the *posterior*. A second result updates the posterior again. Each positive multiplies the *odds* (the chance of having the disease divided by the chance of not having it) by 3.72, and each negative multiplies them by 0.269. That holds only if the second result can make its own mistakes, independently of the first; the same blood sample run twice mostly repeats the first result's mistakes.

> 📈 *(central figure)*

<sub>P1 · explain · `00_mathematical_foundations/03_probability/01_probability_fundamentals_bayes.ipynb`</sub>

### Distributions & Sampling

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P4 · predict · `00_mathematical_foundations/03_probability/02_distributions_sampling.ipynb`</sub>

### MLE & MAP Estimation

_(plain paragraph not yet written — teach-back pending)_

> 📈 *(central figure)*

<sub>P1 · predict · `00_mathematical_foundations/03_probability/03_mle_map_estimation.ipynb`</sub>
