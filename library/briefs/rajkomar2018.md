# rajkomar2018 — study brief

## Citation
Rajkomar, A., Oren, E., Chen, K., et al., Corrado, G. S. and Dean, J. (2018). Scalable and accurate deep learning with electronic health records. npj Digital Medicine 1:18.

## Central figure
Figure 3: one patient's record as a timeline. Horizontal axis: time, with a close-up of the most recent data before a prediction made 24 h after admission. Vertical: one line per data type, a circle wherever at least one token exists. Tokens the model attended to are in red. The patient, a woman with metastatic breast cancer, was given a 19.9% risk of death (the baseline score gave 9.3%) and died 10 days after admission. Claim: the model picks up features "relevant to the prediction". It used attention models (TANNs), one per data type; the paper calls it a proof of concept.

## Result
216,221 adults (two US centres, hospitalised at least 24 h); each whole record, in FHIR format and time order, became a sequence of tokens. Three models were ensembled: a recurrent network (LSTM), an attention-based one (TANN) and boosted time-based decision stumps. In-hospital mortality 24 h after admission: AUROC 0.95 (95% CI 0.94–0.96) at Hospital A and 0.93 (0.92–0.94) at Hospital B, against 0.85 and 0.86 for a 28-factor logistic early-warning score. Readmission at discharge: 0.77 and 0.76. Stay of 7 days or more, at 24 h: 0.86 and 0.85. Only Hospital B's data held free-text notes. Named limits: retrospective; better prediction may not mean better care, so prospective trials are needed; the contribution of notes was not isolated.

## What synthetic data cannot test
- That raw records predict death better than a curated score: that needs real records, real deaths and their missing and miscoded entries.
- That reading unharmonised records works at separate sites: our departments share one generator.
- That the highlighted tokens are the clinically relevant ones: our notes come from a fixed template whose only signal is complaint and age.

## Reproduce in spirit
1. Treat each triage note as a sequence of characters; predict urgent or not (our notes hold no deaths).
2. Train recurrent networks, the LSTM among them; compare with a rule-based yardstick.
3. Draw one patient's note as a timeline: characters across, the risk after each character up, the symptoms shaded.
4. Check against truth: the generator's own risk, and notes with only the age rewritten.
