# lewis2021 — study brief

## Citation
Lewis, P., Perez, E., Piktus, A., et al. (2021). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. arXiv:2005.11401v4 (12 April 2021).

## Central figure
Figure 3, three panels against K, the number of passages retrieved at test time (up to 50). Left: Natural Questions exact match, RAG-Token and RAG-Sequence. Centre: answer recall at K, the share of questions whose answer is in the K passages, for RAG's retriever, fixed DPR and BM25. Right: MS-MARCO Bleu-1 and Rouge-L. Claim: more passages at test time steadily help RAG-Sequence on open-domain questions; RAG-Token peaks at 10.

## Result
A retriever p(z|x) ∝ exp(d(z)·q(x)) finds passages in a dense index of Wikipedia (December 2018, cut into disjoint 100-word chunks, 21 million); BART-large (400M parameters) reads each and the answers are averaged over the top K, weighted by p(z|x). Trained on question-answer pairs by the marginal likelihood, never told which passage is right; the document encoder stays frozen. The retriever starts from DPR, which did have passage supervision. For a one-token answer RAG-Sequence and RAG-Token are the same model.
- Table 1: Natural Questions 44.5 (RAG-Sequence) against 34.5 for a closed-book T5-11B.
- Table 6: learned search beat BM25 on every task but FEVER (three-way 74.5 against 75.1).
- Index swap: 82 world leaders who changed; 70% right with the 2016 index on 2016 leaders, 68% for 2018, 12% and 4% when index and year were mismatched. No retraining.
- 11.8% right on Natural Questions when no retrieved passage held the answer.

## What synthetic data cannot test
- That RAG beats closed-book models of billions of parameters on real questions.
- Generation: fewer invented facts, more specific or varied text (human ratings, Tables 4 and 5). Our reader can only point at a number.
- Right answers when no passage holds them: a pointer cannot give one.
- Search over 21 million passages with an approximate index.

## Reproduce in spirit
1. Write an invented guideline; the answer to each question is a number in it.
2. Cut it into chunks; train search and reader from question-answer pairs by the marginal likelihood.
3. Plot recall at K and right answers against K, with BM25 as the ablation.
4. Swap in a new edition without retraining; compare with a closed-book model.
