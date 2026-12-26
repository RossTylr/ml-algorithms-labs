# lester2021 — study brief

## Citation
Lester, B., Al-Rfou, R. and Constant, N. (2021). The Power of Scale for Parameter-Efficient Prompt Tuning. Proceedings of EMNLP 2021, 3045–3059.

## Central figure
Figure 1: SuperGLUE score (vertical, 50 to 100) against model parameters (horizontal, log scale, 10⁸ to 10¹¹). Lines: model tuning, model tuning on all tasks at once, prompt tuning, and prompt design (GPT-3, few examples). Mean and SD over 3 runs for the tuned methods. Claim: prompt tuning lags on small models and matches model tuning at 11 billion parameters.

## Result
The pre-trained T5 is frozen; P learned vectors of width E are put in front of the embedded input and only those P·E numbers are trained, by the usual cross-entropy. The answer is written as words, with no task-specific output layer. Default P = 100, class-label initialisation, 30,000 steps, learning rate 0.3, batch 32, T5 first trained 100,000 further steps as a language model. At 11 billion parameters the prompt matches even multi-task tuning with over 20,000 times fewer task-specific parameters. With P = 5 a prompt is 20,480 numbers (Figure 2). Ablations (Figure 3): one token is enough only for the largest model; beyond 20 tokens gains are marginal; initialisation and pre-training objective matter less as size grows. Prompts transferred better than tuned models on most shifted question-answering sets (Table 1: +12.5 F1 on TextbookQA; better on four of six, worse on two). The paper is about storage per task and says nothing about the memory of attention; a prompt lengthens the input by P.

## What synthetic data cannot test
- That the gap closes at billions of parameters, or on real language: ours are networks of thousands of weights reading binned daily counts.
- The comparison with prompt design: a tiny decoder follows no written instruction.
- Resilience to domain shift, and prompt ensembles.
- Class-label initialisation: our answer words are arbitrary bins.

## Reproduce in spirit
1. Pre-train small decoders of several widths to foretell the next day's binned count.
2. New task: did the level step up in these weeks? The answer is one of two existing codes at the last day.
3. Tune the whole network, or only a prompt in front of the frozen one; each arm's step size chosen on held-back records.
4. Plot test accuracy against network size, and numbers stored per task, over several starts.
