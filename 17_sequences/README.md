# Module 17 — RNNs & Sequences

**Tier** 3 · **Notebooks** 4 · **Prerequisites** 15

> Physiology and notes unfold in time.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Recurrent Networks — RNN, LSTM, GRU & Bidirectional](01_rnn/01_recurrent_networks_rnn_lstm_gru_bidirectional.ipynb) | P1 | predict | `notes` | `rajkomar2018` | Character-level clinical notes |
| 02.01 | [Bahdanau & Luong Attention](02_attention/01_bahdanau_luong_attention.ipynb) | P1 | predict | `notes` |  | Which words drove the triage decision |
| 03.01 | [TCN & WaveNet](03_convolutional_sequences/01_tcn_wavenet.ipynb) | P4 | predict | `vitals` | `zeng2022` | Vitals forecasting; waveform |
| 03.02 | [Neural ODEs](03_convolutional_sequences/02_neural_odes.ipynb) | P2 | decide | `synthetic` |  | Pharmacokinetic trajectories |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 17_sequences` gates the module.
