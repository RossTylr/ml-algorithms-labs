# rajpurkar2017 — study brief

## Citation
Rajpurkar, P., Irvin, J., et al., Lungren, M. P. and Ng, A. Y. (2017). CheXNet: radiologist-level pneumonia detection on chest X-rays with deep learning. arXiv:1711.05225v3.

## Central figure
Figure 2: six chest X-rays (pneumonia, nodule, two masses, pneumothorax, effusion, cardiomegaly) with class activation maps laid over them. No axes: each map is the last convolutional layer's feature maps f_k weighed by the output weights, M_c = Σ_k w_{c,k} f_k, enlarged to the image (section 6). Claim: the network "localizes pathologies it identifies", the areas "most important for making a particular pathology classification". Only correctly classified positives are shown, captioned by one radiologist; no localisation accuracy is measured.

## Result
A 121-layer DenseNet, started from ImageNet weights, trained with Adam (batches of 16, rate 0.001 cut tenfold on plateaus, the model with the lowest validation loss kept) on 98,637 ChestX-ray14 images. Images were downscaled to 224 × 224; the only augmentation was random horizontal flipping. Loss: binary cross-entropy weighted by class frequency. Labels were extracted automatically from radiology reports. On 420 test images read by four Stanford radiologists, each scored against the other four labels, its F1 was 0.435 (95% CI 0.387–0.481) against their average 0.387 (0.330–0.442), difference 0.051 (0.005–0.084). Extended to 14 labels, it had a higher AUROC than earlier work on all 14 (pneumonia 0.7680). Named limits: frontal views only, and no patient history for readers or model.

## What synthetic data cannot test
- That the network reads as well as radiologists: the comparison needs real readers who disagree, and labels taken from reports, not a generator's truth.
- That class activation maps show where disease is on real films. Figure 2 shows only correct cases; our lesions are single bright blobs, and nothing else travels with the label.
- That ImageNet pretraining and 121 layers matter: our network is small and trained from scratch.

## Reproduce in spirit
1. Train a small CNN (convolution, ReLU, max-pooling, global average pooling, one sigmoid output) on lesion and clear patches. Keep the epoch with the lowest validation loss.
2. Compare it with and without random flips, CheXNet's augmentation.
3. Compute M = Σ_k w_k f_k for held-out patches and enlarge it to the patch.
4. Unlike Figure 2, measure localisation: how often the map's peak falls inside the true lesion mask, including for missed lesions and clear patches.
