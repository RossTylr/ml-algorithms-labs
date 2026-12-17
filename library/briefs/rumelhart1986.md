# rumelhart1986 — study brief

## Citation
Rumelhart, D. E., Hinton, G. E. and Williams, R. J. (1986). Learning representations by back-propagating errors. *Nature* 323, 533–536.

## Central figure
Figure 1: a drawn network, not a plot: six on/off inputs, two hidden units, one output, trained to detect mirror symmetry. Numbers on arcs are weights, in nodes biases. Weights mirrored about the middle are equal and opposite, and the two hidden units carry the same weights with opposite signs. A symmetrical input therefore leaves both off; any other switches one on, which suppresses the output. Claim: the training found this solution itself, after 1,425 sweeps through the 64 inputs.

XOR is not in this paper. With two on/off inputs, "symmetrical" is the exact opposite of XOR, so XOR is the smallest case of the same task.

## Result
Back-propagation (eqs 4–7) gives the slope of the squared error (eq. 3) for every weight; eq. 9 moves the weights with momentum. Symmetry detection needs an intermediate layer, as no single input carries evidence (proof credited to Minsky and Papert, 1969). "To break symmetry we start with small random weights" (here ±0.3) is stated in one sentence, without an experiment. Poor local minima were met only in networks "that have just enough connections"; a few more connections give paths around them. The procedure "is not a plausible model of learning in brains".

## What synthetic data cannot test
- That hidden units come to stand for meaningful features of a real task (the family trees of Figs 2–4, where units came to code nationality, generation and branch).
- That poor local minima are rare "with many tasks": one task tells us about one task.
- That useful features appear when nobody knows the pattern in advance: here the generator fixes it.

## Reproduce in spirit
1. Take XOR on four patients; show by hand that one neuron cannot do it and two hidden ones can.
2. Train with eqs 3–9 (squared error, ε 0.1, α 0.9, starts in ±0.3) from many random starts, for several numbers of hidden neurons.
3. Repeat with every hidden neuron given the same start, to show why symmetry must be broken.
4. Count the starts that get stuck with just enough neurons and with a few more.
