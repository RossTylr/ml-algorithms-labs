# frankle2019 — study brief

## Citation
Frankle, J. and Carbin, M. (2019). The lottery ticket hypothesis: finding sparse, trainable neural networks. *International Conference on Learning Representations (ICLR)*. arXiv:1803.03635v5. (Carbin, not "Carlin" as in `library/curated.yaml`.)

## Central figure
Figure 4, Lenet (two hidden layers, 300 and 100) on MNIST digits. x: percent of weights remaining, 100 down to 0.3, log scale. y: (a) iteration with the lowest validation loss, and test accuracy there; (b) test accuracy after 50,000 iterations. Lines: winning tickets, and the same connections with new random weights, pruned iteratively or in one shot; mean of five trials. Figure 1 adds random subnetworks.

Method: train, cut the smallest 20% of surviving weights in each layer (the output layer at half that rate), put the survivors back to their *original first weights*, and repeat.

Claim: a randomly started dense network contains a subnetwork which, trained alone from its original first weights, matches the full network's accuracy in at most as many iterations.

## Result
Down to 21% of weights tickets learned faster (early stopping 38% sooner); accuracy rose by over 0.3 points at 13.5% and fell back to the full network's at 3.6%. Given new first weights, the same connections learned slower and lost accuracy from 21.1%. It held for small convolutional networks; for VGG-19 and Resnet-18, only at a lower learning rate or with warmup. Why they train well is left open: their first weights "might land in a region of the loss landscape that is particularly amenable to optimization".

## What synthetic data cannot test
- That tickets exist in the networks and images used in practice (MNIST, CIFAR10): our patches are one bright spot on a smooth texture.
- The conjecture that training "seeks out" a well-started subnetwork: finding one afterwards does not show how training worked.
- That tickets generalise better, or transfer to another task: one generator is one task.

## Reproduce in spirit
1. Train a 64-64 network per clinic; record its first weights.
2. Cut the smallest 20% per layer (output 10%), rewind the survivors, retrain; 20 rounds.
3. Each round, train the same connections from new first weights, and as many connections chosen at random.
4. Plot later error, and the pass with the lowest held-out loss, against percent of weights remaining (log scale).
5. Report where rewound networks beat the controls, and whether they ever beat the full network.
