# roscher2020 — study brief

## Citation
Roscher, R., Bohn, B., Duarte, M. F. and Garcke, J. (2020). Explainable machine learning for scientific insights and discoveries. IEEE Access 8, 42200–42216. doi:10.1109/ACCESS.2020.2976199.

## Central figure
Figure 1, a flow diagram, no axes. The basic chain (grey box): input data → a learnt black-box model → output. Two routes lead to a scientific outcome: explain the output through input–output relations (heatmaps, feature importance), or explain a transparent, interpretable model itself, each using domain knowledge. Green arrows feed domain knowledge into the input, the model or the output to keep the solution scientifically consistent. The claim: an interpretation (a heatmap, a ranking, attention weights) is not yet an explanation. It becomes one only with domain knowledge and a stated analysis goal, so "explainability usually cannot be achieved purely algorithmically".

## Result
A survey, no experiments. It separates transparency (the approach: model, design, algorithm), interpretability (model plus data, put in human terms: saliency masks, heatmaps, proxy models, attention) and explainability (model, data and a person with domain knowledge). Table 1 groups the work surveyed. Group 3a explains outputs with heatmaps or feature importance (plant-stress maps that agreed with an expert's marked cues). Group 3b builds in components such as attention modules (histology networks "very attentive" to cancerous tissue; RETAIN on health records). Group 3c checks interpretations against domain knowledge (a skin-lesion classifier penalised for using coloured patches found only in benign images). Section II.C warns that explanations can manipulate: people grow more confident in a false possibility once asked to explain it.

## What synthetic data cannot test
- Whether clinicians reading heatmaps on real images agree with them, or grow over-confident: that needs a reader study.
- Discovery: with a known generator a heatmap can only confirm what was built in; it cannot reveal anything new.
- Real confounders that travel with the label (rulers, skin markers, coloured patches): this generator adds nothing beside the lesion unless a notebook plants it.

## Reproduce in spirit
1. Train a small CNN and a small vision transformer on lesion patches.
2. Draw the interpretations the survey names (gradient heatmaps, attention weights) for held-out patients.
3. Use the generator's lesion masks as the domain knowledge: score each map against where the lesion truly is.
4. Check consistency a posteriori: does a map change when the network's learning is taken away?
