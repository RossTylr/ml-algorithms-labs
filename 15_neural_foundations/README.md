# Module 15 — Neural Network Foundations

**Tier** 2 · **Notebooks** 6 · **Prerequisites** 00, 05

> From scratch before any framework.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Perceptron to MLP — Hidden Layers & Universal Approximation](01_neurons/01_perceptron_to_mlp_hidden_layers_universal_approximation.ipynb) | P1 | predict | `synthetic` | `rumelhart1986` | Separable, then XOR |
| 02.01 | [Chain Rule on a Computational Graph](02_backprop/01_chain_rule_on_a_computational_graph.ipynb) | P1 | predict | `synthetic` | `rumelhart1986` | A 2-1-1 network by hand and by autograd |
| 03.01 | [Optimisers & Learning-Rate Schedules](03_training/01_optimisers_learning_rate_schedules.ipynb) | P1 | predict | `synthetic` |  | 2D loss surface |
| 03.03 | [Regularisation — Dropout, BatchNorm, Weight Decay](03_training/03_regularisation_dropout_batchnorm_weight_decay.ipynb) | P1 | predict | `imaging` | `gal2016` | Overfitting a small radiology set |
| 03.04 | [Weight Initialisation](03_training/04_weight_initialisation.ipynb) | P1 | predict | `imaging` |  | Deep MLP stability |
| 03.05 | [Loss Functions](03_training/05_loss_functions.ipynb) | P1 | predict | `imaging` | `frankle2019` | CE, focal (rare lesions), triplet, hinge |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 15_neural_foundations` gates the module.
