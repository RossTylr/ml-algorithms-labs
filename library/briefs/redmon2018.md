# redmon2018 — study brief

## Citation
Redmon, J. and Farhadi, A. (2018). YOLOv3: an incremental improvement. arXiv:1804.02767v1. A technical report.

## Central figure
Figure 2, reused from YOLO9000, has no axes: a grid of cells, one prior box (width p_w, height p_h) and the predicted box. Each prior in each cell outputs t_x, t_y, t_w, t_h, and the box is b_x = σ(t_x) + c_x, b_y = σ(t_y) + c_y, b_w = p_w e^{t_w}, b_h = p_h e^{t_h}, (c_x, c_y) being the cell's offset. The sigmoid keeps the centre inside its cell. The claim: offsets from cluster priors, with a sigmoid centre, train stably. Centre offsets scaled by the box size "decreased model stability"; linear rather than logistic offsets gave "a couple point drop in mAP" (section 4).

## Result
Priors come from k-means on the training boxes' widths and heights: 9 on COCO, 3 at each of 3 scales. Boxes are trained with squared error, objectness by logistic regression: target 1 for the one prior overlapping a truth best; other priors overlapping a truth by more than 0.5 are ignored. The scales are joined as in a feature pyramid (FPN): a map upsampled ×2 is concatenated with an earlier one. Backbone: Darknet-53.

On COCO, YOLOv3-608 has AP50 57.9 at 51 ms, against 57.5 at 198 ms for RetinaNet-101-800. Over IoU 0.5–0.95 its AP is 33.0 against RetinaNet's best 40.8: it "struggles to get the boxes perfectly aligned". Focal loss and Faster R-CNN's two IoU lines (0.7, 0.3) did not help. The report never describes non-maximum suppression (NMS), inherited from earlier YOLOs.

## What synthetic data cannot test
- Speed: Figures 1 and 3 plot GPU times, which a NumPy network on a CPU cannot be set against.
- Whether 9 priors, three scales or Darknet-53 matter: our lesions come from one generator, in a narrow, known range of sizes.
- Whether IoU 0.5 is the right bar: the paper cites raters who could not tell IoU 0.3 from 0.5; testing that needs real readers and lesion edges.

## Reproduce in spirit
1. Train a small grid detector on synthetic scans of several lesions: per prior, objectness, a σ-offset centre and a log-scale size, assigned by the paper's rule.
2. Compare k-means priors with one prior the size of a cell.
3. Remove duplicate boxes with greedy NMS at several IoU lines, scoring each by AP50.
