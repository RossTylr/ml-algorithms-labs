# Module 18 — Transformers

**Tier** 3 · **Notebooks** 6 · **Prerequisites** 17

> Attention over notes, codes and images.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Self-Attention — Query, Key, Value, Heads & Positions](01_attention/01_self_attention_query_key_value_heads_positions.ipynb) | P1 | predict | `notes` | `vaswani2017` | 'Patient reports chest pain; it started yesterday' — what does 'it' attend to? |
| 02.01 | [Transformer Architectures — Encoder, Decoder & Encoder–Decoder](02_architectures/01_transformer_architectures_encoder_decoder_encoderdecoder.ipynb) | P1 | predict | `notes` | `kaplan2020` | Code→description from scratch |
| 03.01 | [Swin, DeiT & CLIP](03_variants/01_swin_deit_clip.ipynb) | P1 | predict | `imaging` |  | Windows; small-data distillation; image–report pairing |
| 03.02 | [Mixture of Experts](03_variants/02_mixture_of_experts.ipynb) | P1 | predict | `notes` |  | Specialty-routed experts |
| 03.03 | [Flash Attention & Efficient Variants](03_variants/03_flash_attention_efficient_variants.ipynb) | P4 | predict | `synthetic` | `lester2021` | Long records |
| 03.04 | [State Space Models — S4, Mamba](03_variants/04_state_space_models_s4_mamba.ipynb) | P4 | predict | `vitals` | `gu2024` | Long vitals sequences |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 18_transformers` gates the module.
