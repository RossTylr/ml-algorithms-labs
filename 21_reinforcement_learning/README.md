# Module 21 — Reinforcement Learning

**Tier** 3 · **Notebooks** 9 · **Prerequisites** 00, 15

> Sequential decisions under uncertainty — dosing, evacuation, resource allocation.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Exploration vs Exploitation](01_bandits/01_exploration_vs_exploitation.ipynb) | P3 | decide | `synthetic` |  | Five treatment arms with unknown response rates — adaptive trial design — in the spirit of adaptive / response-adaptive randomisation |
| 02.01 | [MDPs & Dynamic Programming](02_tabular/01_mdps_dynamic_programming.ipynb) | P5 | decide | `evac` |  | Casualty evacuation on a 4×4 grid — point of injury to Role 2 |
| 02.02 | [Temporal-Difference Learning — Monte Carlo, TD, SARSA, Q-Learning & TD(λ)](02_tabular/02_temporal_difference_learning_monte_carlo_td_sarsa_q_learning_tdλ.ipynb) | P5 | decide | `evac` |  | Same, dynamics unknown |
| 03.01 | [Deep Q-Networks — DQN, Double, Dueling, PER & Rainbow](03_value_based/01_deep_q_networks_dqn_double_dueling_per_rainbow.ipynb) | P4 | predict | `synthetic` | `mnih2015` | Bed allocation under stochastic arrivals |
| 04.01 | [Policy-Gradient Methods — REINFORCE to SAC](04_policy_based/01_policy_gradient_methods_reinforce_to_sac.ipynb) | P2 | decide | `synthetic` |  | Dose titration as a policy |
| 05.01 | [Model-Based RL — Dyna-Q, World Models, MuZero & Dreamer](05_model_based/01_model_based_rl_dyna_q_world_models_muzero_dreamer.ipynb) | P5 | decide | `evac` |  | Learned evacuation dynamics, imagined rollouts |
| 06.01 | [Hierarchical, Inverse & Multi-Agent RL](06_advanced_rl/01_hierarchical_inverse_multi_agent_rl.ipynb) | P5 | decide | `evac` |  | Sub-goals along the chain; recover a commander's reward from demonstrations; two evac teams cooperating |
| 06.02 | [Offline RL](06_advanced_rl/02_offline_rl.ipynb) | P2 | decide | `admissions` |  | Learning a treatment policy from a fixed registry — CQL, IQL — in the spirit of AI Clinician (sepsis) offline-RL debate |
| 06.03 | [RLHF & DPO](06_advanced_rl/03_rlhf_dpo.ipynb) | P1 | predict | `notes` | `chen2025` | Preference learning from clinician rankings of note summaries |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 21_reinforcement_learning` gates the module.
