# Module 32 — Clinical Language Models

**Tier** 3 · **Notebooks** 7 · **Prerequisites** 12, 18, 28

> Reading and answering from notes — and saying plainly when the answer is not there.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Subword Tokenisation — BPE](01_tokenisation/01_subword_tokenisation_bpe.ipynb) | P4 | explain | `notes` |  | What happens to drug names and abbreviations when a tokeniser has never seen them? |
| 02.01 | [In-Context Learning](02_in_context/01_in_context_learning.ipynb) | P1 | predict | `notes` |  | Do three worked examples beat none when classifying triage urgency? |
| 03.01 | [Retrieval-Augmented Generation — Retrieval & Faithfulness](03_retrieval_generation/01_retrieval_augmented_generation_retrieval_faithfulness.ipynb) | P1 | predict | `notes` |  | Given a triage note, is the right guideline paragraph retrieved, and is the answer faithful to it? Retrieval recall and answer faithfulness are measured separately |
| 04.01 | [Vector Search — HNSW](04_vector_search/01_vector_search_hnsw.ipynb) | P4 | decide | `notes` |  | How much recall is lost searching a guideline index quickly? |
| 05.01 | [Structured Extraction & LLM Evaluation](05_extraction/01_structured_extraction_llm_evaluation.ipynb) | P1 | predict | `notes` |  | Can a model extract what a clinician would from a note, and say when it cannot? |
| 06.01 | [Knowledge Distillation](06_distillation/01_knowledge_distillation.ipynb) | P5 | decide | `notes` |  | Can a small model that runs offline at a forward location keep most of the large one's accuracy? |
| 07.01 | [Vision-Language Retrieval — CLIP-Style](07_image_text/01_vision_language_retrieval_clip_style.ipynb) | P1 | predict | `imaging` |  | Can a text description find the matching lesion image, and what shortcut does it learn? Second dataset: notes, for the text side |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 32_clinical_language` gates the module.
