# Module 30 — Simulation for Health Operations

**Tier** 3 · **Notebooks** 4 · **Prerequisites** 02, 23

> Trying a rota on paper patients first — and knowing when the paper patients can be believed.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Queue Simulation — Can the Simulator Be Trusted?](01_simulator_trust/01_queue_simulation_can_the_simulator_be_trusted.ipynb) | P4 | predict | `ed_queue` |  | Does an emergency department queue model reproduce textbook waits before anyone plans staffing from it? The failure part runs it at utilisation 0.98, shown by a trace plot against the run mean |
| 02.01 | [Monte Carlo Scenario Comparison — Is the Difference Real?](02_scenario_comparison/01_monte_carlo_scenario_comparison_is_the_difference_real.ipynb) | P4 | decide | `ed_queue` |  | Does a fourth clinician on nights cut waits, or was it one lucky run? This is Monte Carlo (independent simulated runs), not MCMC |
| 03.01 | [Sensitivity Analysis — Which Input Deserves Better Data?](03_sensitivity/01_sensitivity_analysis_which_input_deserves_better_data.ipynb) | P4 | decide | `ed_queue` |  | Which input (arrival rate, treatment time, staff) most deserves better data, and where does the staffing decision flip? |
| 04.01 | [Posterior Uncertainty into a Simulator](04_posterior_simulation/01_posterior_uncertainty_into_a_simulator.ipynb) | P5 | decide | `ed_queue` |  | How uncertain is the bed requirement once the casualty rate is itself an estimate? Second dataset: evac, for the evacuation setting |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 30_simulation` gates the module.
