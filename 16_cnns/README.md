# Module 16 — Convolutional Neural Networks

**Tier** 2 · **Notebooks** 5 · **Prerequisites** 15

> Medical imaging from first principles.

## Notebooks

| # | Notebook | Band | Goal | Dataset | Study | Clinical problem |
|---|----------|------|------|---------|-------|------------------|
| 01.01 | [Convolution, Pooling & a First CNN](01_fundamentals/01_convolution_pooling_a_first_cnn.ipynb) | P1 | predict | `imaging` | `rajpurkar2017` | Edge detection on lesion patches |
| 02.01 | [Classic CNN Architectures — LeNet to EfficientNet](02_classic/01_classic_cnn_architectures_lenet_to_efficientnet.ipynb) | P1 | predict | `imaging` | `esteva2017` | Esteva-style: transfer learning vs from-scratch at 100 / 1k / 10k patches |
| 03.01 | [U-Net Segmentation](03_tasks/01_u_net_segmentation.ipynb) | P1 | predict | `imaging` |  | Lesion boundary pixel labelling — in the spirit of U-Net (Ronneberger 2015) on biomedical segmentation |
| 03.02 | [Object Detection — YOLO, R-CNN family, FPN](03_tasks/02_object_detection_yolo_r_cnn_family_fpn.ipynb) | P1 | predict | `synthetic` | `redmon2018` | Boxes around multiple lesions |
| 03.03 | [ConvNeXt](03_tasks/03_convnext.ipynb) | P1 | predict | `imaging` |  | Transformer tricks in a CNN |

## Priority bands

- **P1** Diagnostics — Does this person have the condition? How sure are we?
- **P2** Treatment — What should we do for this person, and what will happen if we do?
- **P3** Efficacy — Did the intervention work, for whom, and by how much?
- **P4** Health tech — Can the system run safely, at scale, in real time?
- **P5** Military thread — Does it hold under austerity, mass casualty and a hostile clock?

## Conventions

Every notebook has seven parts, in order: hook · explainer (🗣️ plain, 💻 developer, 🔬 technical, once) · by hand on
ten patients or fewer · one block per pre-registered experiment · where it breaks · clinical reading · references.
Every number in the prose is one the code printed. `python scripts/validate.py 16_cnns` gates the module.
