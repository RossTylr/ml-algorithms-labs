# esteva2017 — study brief

## Citation
Esteva, A., Kuprel, B., Novoa, R. A., Ko, J., Swetter, S. M., Blau, H. M. and Thrun, S. (2017). Dermatologist-level classification of skin cancer with deep neural networks. *Nature* 542, 115–118. doi:10.1038/nature21056.

## Central figure
Figure 3: sensitivity (x, 0–1) against specificity (y, 0–1). The blue curve is the CNN, drawn by sweeping the threshold t in ŷ = P ≥ t; each red point is one dermatologist asked "biopsy/treat or reassure?"; green is their average ± one SD. Panel a: carcinoma, 135 images (AUC 0.96, 25 dermatologists); melanoma, 130 (0.94, 22); melanoma under dermoscopy, 111 (0.91, 21). Panel b: the full test sets, 707, 225 and 1,010 images (0.96, 0.96, 0.94). Claim: the CNN beats any dermatologist whose point lies below the curve, "which most do".

## Result
Inception v3, pretrained on 1.28 million ImageNet images (1,000 object classes), had its final layer removed and every layer fine-tuned on 129,450 clinical images (1,942 of them the biopsy-proven test set), in 757 training classes from a 2,032-disease taxonomy; a coarse class's probability is the sum over its descendants. RMSProp, rate 0.001 divided by 16 every 30 epochs; random rotation, crop and flip; inputs 299 × 299. Nine-fold cross-validation: three-way accuracy 72.1 ± 0.9% (two dermatologists 65.56%, 66.0%), nine-way 55.4 ± 1.7% (53.3%, 55.0%). The paper has no from-scratch arm: transfer is called "optimal given the amount of data available" (Methods), not tested. The library's "transfer vs scratch at 100/1k/10k" is a test the paper did not run.

## What synthetic data cannot test
- That a CNN reads as well as dermatologists: that needs real readers deciding biopsy or reassurance on biopsy-proven images; a synthetic study's "reader" is a rule.
- That ImageNet pretraining helps on photographs that vary in zoom, angle and lighting: a synthetic source task is not 1.28 million natural images.
- The 757-class partition and the taxonomy sum: a binary task has no hierarchy.
- Performance in clinical use, which the authors say needs "further research".

## Reproduce in spirit
1. Draw Figure 3's form: the CNN's curve, sensitivity on x and specificity on y; a rule-based reader as one point.
2. Train one small CNN from scratch and from weights learnt on a different source task (output layer replaced, every layer fine-tuned), at 100, 1,000 and 10,000 labelled patches.
3. Score both on the same held-out patches; say whether the reader's point falls below each curve.
