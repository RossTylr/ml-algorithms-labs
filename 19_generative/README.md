# Module 19 — Generative Models

**Tier** 3 · **Notebooks** 6 · **Prerequisites** 15, 16, 18

> Synthetic patients, augmented images, privacy-preserving data.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Autoencoders — AE, VAE, β-VAE & VQ-VAE](01_autoencoders/01_autoencoders_ae_vae_β_vae_vq_vae.ipynb) | P1 | predict | `imaging` |  | Lesion patches |
| 02.01 | [Generative Adversarial Networks — GAN to CycleGAN](02_gans/01_generative_adversarial_networks_gan_to_cyclegan.ipynb) | P1 | predict | `imaging` | `goodfellow2014` | Synthetic lesion patches |
| 03.01 | [Diffusion & Flow Matching — DDPM, DDIM & Score-Based](03_diffusion/01_diffusion_flow_matching_ddpm_ddim_score_based.ipynb) | P1 | predict | `imaging` | `song2021` | Patches by denoising |
| 04.01 | [Normalising Flows](04_energy_flows/01_normalising_flows.ipynb) | P2 | decide | `admissions` |  | Synthetic tabular patients with exact likelihood |
| 04.02 | [Boltzmann, RBM & DBN](04_energy_flows/02_boltzmann_rbm_dbn.ipynb) | P1 | predict | `imaging` |  | Energy landscapes |
| 05.01 | [I-JEPA & V-JEPA](05_jepa/01_i_jepa_v_jepa.ipynb) | P1 | predict | `imaging` |  | Predict in embedding space |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 19_generative` gates the module.
